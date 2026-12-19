"""Offline tests for Day 1 hard-suite monitoring, reuse resolution, and report generation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from artifacts import build_report, collect_day1, supervisor_watch  # noqa: E402
from recursor.storage import Store  # noqa: E402


def _make_case(case_id: str, task_id: str, source: str) -> dict:
    return {
        "case_id": case_id,
        "task_id": task_id,
        "candidate_source": source,
        "context_files": [{"path": "include/k.h", "content": "#pragma once\n"}],
        "test_files": [{"path": "test/test_main.cu", "content": "int main() { return 0; }\n"}],
        "build_command": "nvcc -I include -o test.out solution.cu test/*.cu -arch=native",
        "test_command": "./test.out",
        "benchmark_command": "./test.out --perf",
        "timeout_seconds": 60,
    }


def _make_result(batch: dict, *, elapsed: float = 42.0, median_ms: float = 0.5) -> dict:
    results = []
    for case in batch["cases"]:
        cid = case["case_id"]
        sha = hashlib.sha256(case["candidate_source"].encode("utf-8")).hexdigest()
        if cid == "broken":
            results.append({
                "case_id": cid,
                "task_id": case["task_id"],
                "source_sha256": sha,
                "status": "compile_error",
                "timing_samples_ms": [],
                "median_ms": None,
            })
        elif cid == "incorrect":
            results.append({
                "case_id": cid,
                "task_id": case["task_id"],
                "source_sha256": sha,
                "status": "incorrect",
                "timing_samples_ms": [],
                "median_ms": None,
            })
        else:
            results.append({
                "case_id": cid,
                "task_id": case["task_id"],
                "source_sha256": sha,
                "status": "correct",
                "timing_samples_ms": [median_ms] * 30,
                "median_ms": median_ms,
            })
    return {
        "batch_id": batch["batch_id"],
        "environment": {"gpu_name": "Tesla T4", "nvcc_version": "13.0"},
        "results": results,
        "elapsed_seconds": elapsed,
    }


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


class HardMonitorCollectorTests(unittest.TestCase):
    def _setup_workspace(self, tmp: Path, initial_status: dict) -> dict:
        _write_json(tmp / "runs/day1-status.json", initial_status)
        _write_json(tmp / "benchmarks/manifest.json", {"name": "hard", "upstream_commit": "abc", "tasks": []})
        (tmp / "runs/hard-validation/package").mkdir(parents=True, exist_ok=True)
        _write_json(tmp / "runs/hard-validation/package/kernel-metadata.json", {"id": "auroriumnexus/recursor-day1-hard-validation"})
        hard_batch = {
            "batch_id": "day1-hard-validation",
            "cases": [_make_case("reference-185", "CUDA/185", "__global__ void k185() {}")],
        }
        _write_json(tmp / "runs/hard-validation/batch.json", hard_batch)
        _write_json(tmp / "runs/validation/batch.json", {
            "batch_id": "day1-validation",
            "cases": [_make_case("reference-115", "CUDA/115", "__global__ void k115() {}")],
        })
        _write_json(tmp / "runs/haiku-smoke/batch.json", {
            "batch_id": "day1-haiku-smoke",
            "cases": [
                _make_case("broken", "CUDA/102", "broken"),
                _make_case("incorrect", "CUDA/102", "incorrect"),
                _make_case("generated", "CUDA/102", "__global__ void k102() {}"),
            ],
        })
        _write_json(tmp / "runs/probe/output/probe.json", {
            "nvidia_smi": {"returncode": 0, "stdout": "Tesla T4, 7.5"},
            "nvcc": {"returncode": 0, "stdout": "release 13.0"},
            "compile": {"returncode": 0},
            "execution": {"returncode": 0},
        })

        with Store(tmp / "runs/recursor.sqlite") as db:
            db.create_run("day1", {"kind": "day1"})
            db.create_run("day1-haiku", {"kind": "haiku"})
            db.reserve_gpu("day1", "day1-probe", 600)
            db.settle_gpu("day1-probe", 600)
            db.reserve_gpu("day1", "day1-validation", 1800)
            db.reserve_gpu("day1-haiku", "day1-haiku-smoke", 600)
            db.reserve_gpu("day1-haiku", "day1-hard-validation", 1500)

        return hard_batch

    def test_two_slot_gate_waits_while_validation_and_haiku_active(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self._setup_workspace(tmp, {
                "probe": "complete",
                "validation": "running",
                "haiku-smoke": "queued",
                "probe_recorded": True,
                "haiku_submitted": True,
            })
            calls: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                calls.append(cmd)
                kernel = cmd[3]
                if kernel.endswith("probe"):
                    return subprocess.CompletedProcess(cmd, 0, stdout=f'{kernel} has status "complete"', stderr="")
                if kernel.endswith("day1-validation"):
                    return subprocess.CompletedProcess(cmd, 0, stdout=f'{kernel} has status "running"', stderr="")
                if kernel.endswith("haiku-smoke"):
                    return subprocess.CompletedProcess(cmd, 0, stdout=f'{kernel} has status "queued"', stderr="")
                raise AssertionError(f"must not query/push hard-validation while both GPU slots busy: {cmd}")

            with patch.object(collect_day1, "ROOT", tmp), patch("subprocess.run", side_effect=fake_run):
                state = collect_day1.collect()

            self.assertEqual(state["hard-validation"], "waiting for GPU slot")
            self.assertFalse(state.get("hard_validation_submitted", False))
            self.assertFalse(any(c[:3] == ["kaggle", "kernels", "push"] for c in calls))

    def test_submits_once_when_slot_frees_validates_push_and_collects_conservatively(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hard_batch = self._setup_workspace(tmp, {
                "probe": "complete",
                "validation": "running",
                "haiku-smoke": "queued",
                "probe_recorded": True,
                "haiku_submitted": True,
            })
            val_batch = json.loads((tmp / "runs/validation/batch.json").read_text())
            haiku_batch = json.loads((tmp / "runs/haiku-smoke/batch.json").read_text())
            _write_json(tmp / "runs/validation/output/result.json", _make_result(val_batch, elapsed=95.0))
            _write_json(tmp / "runs/haiku-smoke/output/result.json", _make_result(haiku_batch, elapsed=12.0))

            push_cmds: list[list[str]] = []
            hard_pushed = {"done": False}
            reject_first_push = {"active": True}

            def fake_run(cmd, **kwargs):
                if cmd[:3] == ["kaggle", "kernels", "push"]:
                    push_cmds.append(cmd)
                    if reject_first_push["active"]:
                        reject_first_push["active"] = False
                        # Simulate Kaggle CLI returning exit 0 with Kernel push error.
                        return subprocess.CompletedProcess(cmd, 0, stdout="Kernel push error: slot busy", stderr="")
                    hard_pushed["done"] = True
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout="Kernel version 1 successfully pushed.", stderr=""
                    )
                if cmd[:3] == ["kaggle", "kernels", "status"]:
                    kernel = cmd[3]
                    if kernel.endswith("hard-validation"):
                        if not hard_pushed["done"]:
                            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="404 - Not Found")
                        return subprocess.CompletedProcess(cmd, 0, stdout=f'{kernel} has status "complete"', stderr="")
                    return subprocess.CompletedProcess(cmd, 0, stdout=f'{kernel} has status "complete"', stderr="")
                if cmd[:3] == ["kaggle", "kernels", "output"]:
                    kernel = cmd[3]
                    out_dir = Path(cmd[cmd.index("-p") + 1])
                    out_dir.mkdir(parents=True, exist_ok=True)
                    if "hard-validation" in kernel:
                        _write_json(out_dir / "result.json", _make_result(hard_batch, elapsed=61.5))
                    return subprocess.CompletedProcess(cmd, 0, stdout="downloaded", stderr="")
                raise AssertionError(f"unexpected cmd: {cmd}")

            with patch.object(collect_day1, "ROOT", tmp), patch("subprocess.run", side_effect=fake_run):
                # Cycle 1: push returns "Kernel push error" with exit 0 -> must NOT mark submitted.
                state1 = collect_day1.collect()
                self.assertFalse(state1.get("hard_validation_submitted", False))
                self.assertEqual(state1["hard-validation"], "waiting for GPU slot")
                self.assertEqual(len(push_cmds), 1)

                # Cycle 2: status lookup sees 404 -> pushes once -> validates success -> collects & settles 1500s.
                state2 = collect_day1.collect()
                self.assertTrue(state2["hard_validation_submitted"])
                self.assertTrue(state2["hard-validation_recorded"])
                self.assertEqual(len(push_cmds), 2)
                self.assertEqual(push_cmds[1][push_cmds[1].index("--timeout") + 1], "1500")

                # Cycle 3: already submitted & recorded -> never pushes again.
                state3 = collect_day1.collect()
                self.assertEqual(len(push_cmds), 2)
                self.assertTrue(state3["hard-validation_recorded"])

            with Store(tmp / "runs/recursor.sqlite") as db:
                recorded = db.get_batch("day1-hard-validation")
                self.assertIsNotNone(recorded)
                self.assertEqual(recorded["run_id"], "day1-haiku")
                usage = db.gpu_usage()
                self.assertEqual(usage["pending_count"], 0)
                self.assertAlmostEqual(usage["settled_seconds"], 600 + 1800 + 600 + 1500)
                events = [e for e in db.events("day1-haiku") if e["kind"] == "gpu_result_collected"]
                hard_ev = [e for e in events if e["payload"]["batch_id"] == "day1-hard-validation"][0]
                self.assertEqual(hard_ev["payload"]["runner_elapsed_seconds"], 61.5)
                self.assertEqual(hard_ev["payload"]["budget_charge_seconds"], 1500)

    def test_restart_status_lookup_prevents_duplicate_push_and_transient_error_blocks_push(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self._setup_workspace(tmp, {
                "probe": "complete",
                "validation": "complete",
                "haiku-smoke": "queued",
                "probe_recorded": True,
                "validation_recorded": True,
                "haiku_submitted": True,
                # hard_validation_submitted intentionally absent (simulates crash before marker write)
            })
            val_batch = json.loads((tmp / "runs/validation/batch.json").read_text())
            _write_json(tmp / "runs/validation/output/result.json", _make_result(val_batch))

            def fake_run_transient(cmd, **kwargs):
                if cmd[:3] == ["kaggle", "kernels", "push"]:
                    raise AssertionError("must NOT push when pre-push status lookup hits transient timeout")
                kernel = cmd[3]
                if kernel.endswith("hard-validation"):
                    raise subprocess.TimeoutExpired(cmd, 75)
                if kernel.endswith("haiku-smoke"):
                    return subprocess.CompletedProcess(cmd, 0, stdout=f'{kernel} has status "queued"', stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout=f'{kernel} has status "complete"', stderr="")

            with patch.object(collect_day1, "ROOT", tmp), patch("subprocess.run", side_effect=fake_run_transient):
                state_t = collect_day1.collect()
            self.assertFalse(state_t.get("hard_validation_submitted", False))

            def fake_run_already_running(cmd, **kwargs):
                if cmd[:3] == ["kaggle", "kernels", "push"]:
                    raise AssertionError("must NOT duplicate push when status lookup shows already running")
                kernel = cmd[3]
                if kernel.endswith("hard-validation"):
                    return subprocess.CompletedProcess(cmd, 0, stdout=f'{kernel} has status "running"', stderr="")
                if kernel.endswith("haiku-smoke"):
                    return subprocess.CompletedProcess(cmd, 0, stdout=f'{kernel} has status "queued"', stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout=f'{kernel} has status "complete"', stderr="")

            with patch.object(collect_day1, "ROOT", tmp), patch("subprocess.run", side_effect=fake_run_already_running):
                state_r = collect_day1.collect()

            self.assertTrue(state_r["hard_validation_submitted"])
            self.assertEqual(state_r["hard-validation"], "running")


class HardReportAndSupervisorTests(unittest.TestCase):
    def _make_manifest_task(
        self,
        num: int,
        family: str,
        split: str,
        difficulty: str,
        *,
        source_digest: str = "src-same",
        test_digest: str = "tst-same",
        build_command: str = "nvcc -I include -o test.out solution.cu test/*.cu",
    ) -> dict:
        return {
            "task_id": f"CUDA/{num}",
            "family": family,
            "split": split,
            "difficulty": difficulty,
            "tags": ["kernel"],
            "min_cuda_toolkit": "12.2",
            "source_digest": f"{source_digest}-{num}",
            "adapted_test_digest": f"{test_digest}-{num}",
            "build_command": build_command,
        }

    def test_report_reuse_matching_vs_changed_digests_and_new_priority(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Build a 20-task manifest (12 hard, 8 medium: 8H+4M dev, 4H+4M heldout)
            spec = [
                # dev hard (8), dev medium (4)
                (185, "memory_layout", "development", "hard"),
                (207, "memory_layout", "development", "hard"),
                (115, "memory_layout", "development", "medium"),
                (134, "reductions", "development", "hard"),
                (189, "reductions", "development", "hard"),
                (90, "reductions", "development", "medium"),
                (168, "tiled_numerics", "development", "hard"),
                (120, "tiled_numerics", "development", "hard"),
                (14, "tiled_numerics", "development", "medium"),
                (121, "stencils", "development", "hard"),
                (231, "stencils", "development", "hard"),
                (20, "stencils", "development", "medium"),
                # heldout hard (4), heldout medium (4)
                (172, "memory_layout", "heldout", "hard"),
                (22, "memory_layout", "heldout", "medium"),
                (136, "reductions", "heldout", "hard"),
                (99, "reductions", "heldout", "medium"),
                (126, "tiled_numerics", "heldout", "hard"),
                (106, "tiled_numerics", "heldout", "medium"),
                (124, "stencils", "heldout", "hard"),
                (114, "stencils", "heldout", "medium"),
            ]
            new_tasks = []
            qual_tasks = []
            for num, fam, split, diff in spec:
                new_tasks.append(self._make_manifest_task(num, fam, split, diff))
                if num in {115, 90, 168, 14, 20, 22, 99, 126, 106, 114}:
                    # Make CUDA/99 have changed adapted_test_digest, CUDA/106 changed build_command, CUDA/114 changed source_digest
                    tdig = "tst-old" if num == 99 else "tst-same"
                    sdig = "src-old" if num == 114 else "src-same"
                    bcmd = "nvcc -std=c++17 -I include -o test.out solution.cu test/*.cu" if num == 106 else "nvcc -I include -o test.out solution.cu test/*.cu"
                    qual_tasks.append(self._make_manifest_task(num, fam, split, diff, source_digest=sdig, test_digest=tdig, build_command=bcmd))

            _write_json(tmp / "benchmarks/manifest.json", {"name": "RECURSOR-20 v2", "upstream_commit": "pin1", "tasks": new_tasks})
            _write_json(tmp / "benchmarks/qualification_manifest.json", {"name": "RECURSOR-20 v1", "upstream_commit": "pin1", "tasks": qual_tasks})

            # Qualification output has results for all qual_tasks + an old GPT-4o smoke that must be ignored
            qual_results = [
                {
                    "case_id": f"reference-{t['task_id'].split('/')[1]}",
                    "task_id": t["task_id"],
                    "status": "correct",
                    "timing_samples_ms": [1.0] * 30,
                    "median_ms": 1.0,
                }
                for t in qual_tasks
            ]
            qual_results.append({"case_id": "generated", "task_id": "CUDA/102", "status": "incorrect", "timing_samples_ms": [], "median_ms": None})
            _write_json(tmp / "runs/validation/output/result.json", {"batch_id": "day1-validation", "results": qual_results, "elapsed_seconds": 50.0})

            # Hard-validation output overrides CUDA/115 with a newer timing and provides CUDA/185; leaves CUDA/99, 106, 114 pending
            _write_json(tmp / "runs/hard-validation/output/result.json", {
                "batch_id": "day1-hard-validation",
                "results": [
                    {"case_id": "reference-115", "task_id": "CUDA/115", "status": "correct", "timing_samples_ms": [0.25] * 30, "median_ms": 0.25},
                    {"case_id": "reference-185", "task_id": "CUDA/185", "status": "correct", "timing_samples_ms": [0.75] * 30, "median_ms": 0.75},
                ],
                "elapsed_seconds": 25.0,
            })
            _write_json(tmp / "runs/haiku-smoke/output/result.json", {
                "batch_id": "day1-haiku-smoke",
                "results": [
                    {"case_id": "broken", "task_id": "CUDA/102", "status": "compile_error", "timing_samples_ms": [], "median_ms": None},
                    {"case_id": "incorrect", "task_id": "CUDA/102", "status": "incorrect", "timing_samples_ms": [], "median_ms": None},
                    {"case_id": "generated", "task_id": "CUDA/102", "status": "correct", "timing_samples_ms": [0.12] * 30, "median_ms": 0.12},
                ],
                "elapsed_seconds": 8.0,
            })
            _write_json(tmp / "runs/probe/output/probe.json", {
                "nvidia_smi": {"returncode": 0, "stdout": "Tesla T4, 7.5"},
                "nvcc": {"returncode": 0, "stdout": "Cuda compilation tools, release 13.0"},
                "compile": {"returncode": 0},
                "execution": {"returncode": 0},
            })
            _write_json(tmp / "runs/generated.json", {
                "provider": "anthropic",
                "model": "claude-haiku-5-5",
                "source": "__global__ void k() {}",
                "usage": {"total_tokens": 523},
                "elapsed_seconds": 4.75,
            })
            _write_json(tmp / "runs/day1-status.json", {
                "probe": "complete",
                "validation": "complete",
                "haiku-smoke": "complete",
                "hard-validation": "running",
            })

            resolved = build_report.resolve_active_results(tmp)
            by_cid = {e["case_id"]: e for e in resolved["entries"]}

            # New hard-validation result takes precedence over matching qualification result (CUDA/115)
            self.assertEqual(by_cid["reference-115"]["provenance"], "hard-validation")
            self.assertEqual(by_cid["reference-115"]["result"]["median_ms"], 0.25)
            # New task CUDA/185 uses hard-validation result
            self.assertEqual(by_cid["reference-185"]["provenance"], "hard-validation")
            # Exact-match tasks reuse qualification result (e.g. CUDA/90, 168, 14, 20, 22, 126)
            self.assertEqual(by_cid["reference-90"]["provenance"], "qualification (reused)")
            self.assertEqual(by_cid["reference-126"]["result"]["median_ms"], 1.0)
            # Changed test/build/source digests MUST NOT reuse qualification result
            for changed in ("reference-99", "reference-106", "reference-114"):
                self.assertEqual(by_cid[changed]["provenance"], "hard-validation (pending)")
                self.assertEqual(by_cid[changed]["result"], {})

            build_report.main(root=tmp)
            html_text = (tmp / "artifacts/day1-report.html").read_text(encoding="utf-8")
            self.assertIn("12H / 8M", html_text)
            self.assertIn("Tesla T4, 7.5", html_text)
            self.assertIn("Backboard-generated (Haiku)", html_text)
            self.assertIn("HAIKU SMOKE VERIFIED", html_text)
            self.assertIn("CUDA/102 (smoke-only outside the 20)", html_text)

    def test_supervisor_watch_requires_returned_hard_refs_and_qualification_haiku(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            _write_json(tmp / "runs/day1-status.json", {
                "probe": "complete",
                "validation": "complete",
                "haiku-smoke": "complete",
                "hard-validation": "complete",
                "probe_recorded": True,
                "validation_recorded": True,
                "haiku-smoke_recorded": True,
                "hard-validation_recorded": True,
            })
            _write_json(tmp / "runs/probe/output/probe.json", {"compile": {"returncode": 0}, "execution": {"returncode": 0}})
            _write_json(tmp / "runs/validation/output/result.json", {"results": [{"case_id": "reference-115", "status": "correct", "timing_samples_ms": [1.0]}]})
            _write_json(tmp / "runs/haiku-smoke/output/result.json", {"results": [{"case_id": "generated", "status": "correct", "timing_samples_ms": [1.0]}]})
            _write_json(tmp / "runs/hard-validation/batch.json", {
                "batch_id": "day1-hard-validation",
                "cases": [
                    {"case_id": "reference-185"},
                    {"case_id": "reference-207"},
                ],
            })
            _write_json(tmp / "runs/hard-validation/output/result.json", {
                "results": [{"case_id": "reference-185", "status": "correct", "timing_samples_ms": [1.0]}]
            })

            with patch("subprocess.run", return_value=subprocess.CompletedProcess(["pgrep"], 1, stdout="", stderr="")):
                snap_missing_ref = supervisor_watch.snapshot(root=tmp)
            # Missing reference-207 -> NOT done yet
            self.assertFalse(supervisor_watch.done(snap_missing_ref))

            # Add reference-207, but mark haiku-smoke not yet recorded -> NOT done
            _write_json(tmp / "runs/hard-validation/output/result.json", {
                "results": [
                    {"case_id": "reference-185", "status": "correct", "timing_samples_ms": [1.0]},
                    {"case_id": "reference-207", "status": "correct", "timing_samples_ms": [1.0]},
                ]
            })
            with patch("subprocess.run", return_value=subprocess.CompletedProcess(["pgrep"], 1, stdout="", stderr="")):
                snap_ready = supervisor_watch.snapshot(root=tmp)
            self.assertTrue(supervisor_watch.done(snap_ready))

            snap_wait_haiku = dict(snap_ready, status={**snap_ready["status"], "haiku-smoke_recorded": False, "haiku-smoke": "running"})
            self.assertFalse(supervisor_watch.done(snap_wait_haiku))

            snap_wait_qual = dict(snap_ready, status={**snap_ready["status"], "validation_recorded": False, "validation": "running"})
            self.assertFalse(supervisor_watch.done(snap_wait_qual))


if __name__ == "__main__":
    unittest.main()
