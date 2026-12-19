"""End-to-end integration tests for RECURSOR packaging, CLI, benchmarks, and resume."""

from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recursor import benchmarks, cli, kaggle_worker  # noqa: E402
from recursor.storage import Store  # noqa: E402


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False


def _run_cli(argv: list[str]) -> tuple[int, dict[str, object], str]:
    buf = io.StringIO()
    with redirect_stdout(buf), patch.object(cli, "_load_local_env"):
        rc = cli.main(argv)
    raw = buf.getvalue()
    return rc, json.loads(raw), raw


def _build_mock_result(batch: dict[str, object], elapsed_seconds: float = 12.5) -> dict[str, object]:
    results = []
    for case in batch["cases"]:  # type: ignore[index]
        cid = case["case_id"]
        src = case["candidate_source"]
        sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
        if cid == "broken":
            results.append(
                {
                    "case_id": cid,
                    "task_id": case["task_id"],
                    "source_sha256": sha,
                    "status": "compile_error",
                    "compile_exit_code": 1,
                    "test_exit_code": None,
                    "benchmark_exit_code": None,
                    "timing_samples_ms": [],
                    "median_ms": None,
                    "compile_log": "error: syntax",
                    "test_log": "",
                    "benchmark_log": "",
                    "elapsed_seconds": 0.4,
                }
            )
        elif cid == "incorrect":
            results.append(
                {
                    "case_id": cid,
                    "task_id": case["task_id"],
                    "source_sha256": sha,
                    "status": "incorrect",
                    "compile_exit_code": 0,
                    "test_exit_code": 1,
                    "benchmark_exit_code": None,
                    "timing_samples_ms": [],
                    "median_ms": None,
                    "compile_log": "",
                    "test_log": "mismatch",
                    "benchmark_log": "",
                    "elapsed_seconds": 0.6,
                }
            )
        else:
            results.append(
                {
                    "case_id": cid,
                    "task_id": case["task_id"],
                    "source_sha256": sha,
                    "status": "correct",
                    "compile_exit_code": 0,
                    "test_exit_code": 0,
                    "benchmark_exit_code": 0,
                    "timing_samples_ms": [0.41, 0.42, 0.43],
                    "median_ms": 0.42,
                    "compile_log": "",
                    "test_log": "PASS",
                    "benchmark_log": "RECURSOR_TIMING_MS=0.42",
                    "elapsed_seconds": 1.2,
                }
            )
    return {
        "batch_id": batch["batch_id"],
        "environment": {
            "gpu_name": "Tesla T4",
            "nvcc_version": "12.2 (V12.2.140)",
            "compute_capability": "7.5",
        },
        "results": results,
        "elapsed_seconds": elapsed_seconds,
    }


class IntegrationTests(unittest.TestCase):
    def test_packaging_pyproject_and_kaggle_bundle(self) -> None:
        pyproject_path = REPO_ROOT / "pyproject.toml"
        self.assertTrue(pyproject_path.is_file())
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

        self.assertEqual(data["project"]["name"], "recursor")
        self.assertEqual(data["project"]["scripts"]["recursor"], "recursor.cli:main")
        includes = data["tool"]["setuptools"]["packages"]["find"]["include"]
        self.assertIn("recursor*", includes)
        self.assertIn("worker*", includes)
        self.assertIn("*.py", data["tool"]["setuptools"]["package-data"]["worker"])
        self.assertTrue((REPO_ROOT / "recursor" / "__main__.py").is_file())

        with self.assertRaises(SystemExit) as ctx:
            with redirect_stdout(io.StringIO()):
                cli.main(["--help"])
        self.assertEqual(ctx.exception.code, 0)

        with tempfile.TemporaryDirectory() as tmp_dir:
            pkg_dir = kaggle_worker.package_batch(
                {"batch_id": "pkg-check", "cases": []},
                Path(tmp_dir) / "pkg",
                "alice/recursor-pkg-check",
            )
            meta = json.loads((pkg_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
            self.assertIs(meta["is_private"], True)
            self.assertIs(meta["enable_gpu"], True)
            self.assertIs(meta["enable_internet"], False)
            self.assertEqual(meta["accelerator"], "NvidiaTeslaT4")
            script_text = (pkg_dir / "kernel.py").read_text(encoding="utf-8")
            self.assertIn("/kaggle/working", script_text)

    def test_benchmark_adapter_20_split_and_cli_prepare(self) -> None:
        with patch("urllib.request.urlopen", side_effect=AssertionError("offline test")):
            manifest = benchmarks.prepare(root=REPO_ROOT)
            ref_cases = benchmarks.reference_cases(root=REPO_ROOT)
            rc, out, _ = _run_cli(["--root", str(REPO_ROOT), "benchmark", "prepare"])

        self.assertEqual(rc, cli.EXIT_OK)
        self.assertTrue(out["ok"])
        self.assertEqual(out["schema_version"], 2)
        self.assertEqual(out["version"], "v2")
        self.assertEqual(out["hardware_target"]["cuda_toolkit"], "13.0")
        self.assertEqual(out["hardware_target"]["sm"], "7.5")
        self.assertEqual(out["total_tasks"], 20)
        self.assertEqual(out["development_tasks"], 12)
        self.assertEqual(out["heldout_tasks"], 8)
        self.assertEqual(out["difficulties"], {"hard": 12, "medium": 8})
        self.assertEqual(
            out["difficulty_by_split"],
            {"development": {"hard": 8, "medium": 4}, "heldout": {"hard": 4, "medium": 4}},
        )
        self.assertEqual(len(manifest["tasks"]), 20)
        self.assertNotIn("CUDA/102", {t["task_id"] for t in manifest["tasks"]})
        self.assertEqual(len(ref_cases), 20)
        for fam in ("memory_layout", "reductions", "tiled_numerics", "stencils"):
            self.assertEqual(out["families"][fam], {"development": 3, "heldout": 2})

        for case in ref_cases:
            self.assertTrue(case["case_id"].startswith("reference-"))
            self.assertIn("-arch=native", case["build_command"])
            self.assertEqual(
                sum("RECURSOR_TIMING_MS" in tf["content"] for tf in case["test_files"]),
                1,
            )

    def test_heldout_prompt_prohibition_and_inference_isolation(self) -> None:
        heldout_ids = [
            "CUDA/172",
            "CUDA/22",
            "CUDA/136",
            "CUDA/99",
            "CUDA/126",
            "CUDA/106",
            "CUDA/124",
            "CUDA/114",
        ]
        for tid in heldout_ids:
            with self.subTest(task_id=tid):
                with self.assertRaises(ValueError):
                    benchmarks.prompt_for(tid, root=REPO_ROOT)
                with self.assertRaises(ValueError):
                    benchmarks.prompt_for(tid, root=REPO_ROOT, allow_smoke=True)

        # CUDA/102 is smoke-only outside the 20-task suite: prompt_for rejects by default,
        # while allow_smoke=True and smoke_prompt() succeed.
        with self.assertRaises(ValueError):
            benchmarks.prompt_for("CUDA/102", root=REPO_ROOT)
        self.assertIn("k_backgroundSubtraction", benchmarks.prompt_for("CUDA/102", root=REPO_ROOT, allow_smoke=True))
        self.assertIn("k_backgroundSubtraction", benchmarks.smoke_prompt(root=REPO_ROOT))

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "recursor.db"
            env = {
                "BACKBOARD_API_KEY": "secret-should-not-be-used",
                "BACKBOARD_PROVIDER": "openai",
                "BACKBOARD_MODEL": "gpt-4o",
                "KAGGLE_KERNEL_ID": "alice/recursor-day1",
            }
            with patch.dict(os.environ, env, clear=False):
                with patch("urllib.request.urlopen", side_effect=AssertionError("must not call Backboard")):
                    with patch("subprocess.run", side_effect=AssertionError("must not call Kaggle")):
                        rc, out, _ = _run_cli(
                            [
                                "--root",
                                str(REPO_ROOT),
                                "--db",
                                str(db_path),
                                "run",
                                "smoke",
                                "--task-id",
                                "CUDA/172",
                            ]
                        )
            self.assertEqual(rc, cli.EXIT_ERROR)
            self.assertFalse(out["ok"])
            self.assertIn("development split", out["error"])

        # Probe and reference-only validate must succeed with NO BACKBOARD_API_KEY set.
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "probe_val.db"
            clean_env = {k: v for k, v in os.environ.items() if not k.startswith("BACKBOARD_")}
            clean_env["KAGGLE_USERNAME"] = "alice"

            def fake_kaggle(cmd, **kwargs):
                if cmd[:3] == ["kaggle", "kernels", "push"]:
                    pkg_dir = Path(cmd[cmd.index("-p") + 1])
                    script_text = (pkg_dir / "kernel.py").read_text(encoding="utf-8")
                    batch_line = [ln for ln in script_text.splitlines() if ln.startswith("EMBEDDED_BATCH_JSON = ")][0]
                    batch_obj = json.loads(eval(batch_line.split(" = ", 1)[1]))  # noqa: S307
                    fake_kaggle.last_batch = batch_obj
                    return subprocess.CompletedProcess(cmd, 0, stdout="pushed", stderr="")
                if cmd[:3] == ["kaggle", "kernels", "status"]:
                    kid = cmd[3]
                    return subprocess.CompletedProcess(cmd, 0, stdout=f'{kid} has status "complete"', stderr="")
                if cmd[:3] == ["kaggle", "kernels", "output"]:
                    out_dir = Path(cmd[cmd.index("-p") + 1])
                    out_dir.mkdir(parents=True, exist_ok=True)
                    result = _build_mock_result(fake_kaggle.last_batch, elapsed_seconds=4.0)
                    (out_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, stdout="downloaded", stderr="")
                raise AssertionError(f"unexpected cmd: {cmd}")

            with patch.dict(os.environ, clean_env, clear=True):
                with patch("urllib.request.urlopen", side_effect=AssertionError("must not call Backboard")):
                    with patch("subprocess.run", side_effect=fake_kaggle):
                        rc_probe, out_probe, _ = _run_cli(
                            [
                                "--root",
                                str(REPO_ROOT),
                                "--db",
                                str(db_path),
                                "worker",
                                "probe",
                                "--poll-seconds",
                                "0",
                            ]
                        )
                        rc_val, out_val, _ = _run_cli(
                            [
                                "--root",
                                str(REPO_ROOT),
                                "--db",
                                str(db_path),
                                "run",
                                "validate",
                                "--poll-seconds",
                                "0",
                            ]
                        )

            self.assertEqual(rc_probe, cli.EXIT_OK)
            self.assertTrue(out_probe["ok"])
            self.assertEqual(out_probe["environment"]["gpu_name"], "Tesla T4")

            self.assertEqual(rc_val, cli.EXIT_OK)
            self.assertTrue(out_val["ok"])
            self.assertEqual(out_val["reference_summary"]["total"], 20)
            self.assertEqual(out_val["reference_summary"]["development_correct"], 12)
            self.assertEqual(out_val["reference_summary"]["heldout_correct"], 8)
            self.assertEqual(
                out_val["reference_summary"]["by_difficulty"],
                {"hard": {"total": 12, "correct": 12}, "medium": {"total": 8, "correct": 8}},
            )

    def test_smoke_pipeline_mocked_gpu_and_inference(self) -> None:
        secret_key = "bb-super-secret-do-not-leak"
        generated_cu = (
            "#include <cuda_runtime.h>\n"
            '#include "k_backgroundSubtraction.h"\n'
            "__global__ void k_backgroundSubtraction(float* a, float* b, float* c, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < n) c[i] = a[i] - b[i];\n"
            "}\n"
        )
        cli_calls: list[list[str]] = []
        captured_batch: dict[str, object] = {}

        def fake_urlopen(req, timeout=None):
            return _FakeHTTPResponse(
                {
                    "status": "COMPLETED",
                    "content": f"```cuda\n{generated_cu}```",
                    "message_id": "msg-smoke-1",
                    "thread_id": "thr-smoke-1",
                    "model_provider": "openai",
                    "model_name": "gpt-4o",
                    "usage": {"total_tokens": 100},
                }
            )

        def fake_kaggle(cmd, **kwargs):
            cli_calls.append(cmd)
            if cmd[:3] == ["kaggle", "kernels", "push"]:
                pkg_dir = Path(cmd[cmd.index("-p") + 1])
                script_text = (pkg_dir / "kernel.py").read_text(encoding="utf-8")
                batch_line = [ln for ln in script_text.splitlines() if ln.startswith("EMBEDDED_BATCH_JSON = ")][0]
                captured_batch["value"] = json.loads(eval(batch_line.split(" = ", 1)[1]))  # noqa: S307
                return subprocess.CompletedProcess(cmd, 0, stdout="pushed", stderr="")
            if cmd[:3] == ["kaggle", "kernels", "status"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=f'{cmd[3]} has status "complete"', stderr="")
            if cmd[:3] == ["kaggle", "kernels", "output"]:
                out_dir = Path(cmd[cmd.index("-p") + 1])
                out_dir.mkdir(parents=True, exist_ok=True)
                result = _build_mock_result(captured_batch["value"], elapsed_seconds=12.5)
                (out_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="downloaded", stderr="")
            raise AssertionError(f"unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            db_path = tmp / "smoke.db"
            env = {
                "BACKBOARD_API_KEY": secret_key,
                "BACKBOARD_PROVIDER": "openai",
                "BACKBOARD_MODEL": "gpt-4o",
                "KAGGLE_KERNEL_ID": "alice/recursor-day1",
            }
            with patch.dict(os.environ, env, clear=False):
                with patch("urllib.request.urlopen", side_effect=fake_urlopen):
                    with patch("subprocess.run", side_effect=fake_kaggle):
                        rc, out, raw = _run_cli(
                            [
                                "--root",
                                str(REPO_ROOT),
                                "--db",
                                str(db_path),
                                "run",
                                "smoke",
                                "--batch-id",
                                "smoke-test-1",
                                "--timeout",
                                "900",
                                "--poll-seconds",
                                "0",
                            ]
                        )

            self.assertEqual(rc, cli.EXIT_OK)
            self.assertTrue(out["ok"])
            self.assertTrue(out["smoke"]["smoke_passed"])
            self.assertEqual(out["summary"]["case_count"], 3)
            self.assertGreaterEqual(out["settled_seconds"], 12.5)
            self.assertNotIn(secret_key, raw)

            push_cmd = cli_calls[0]
            self.assertEqual(push_cmd[:3], ["kaggle", "kernels", "push"])
            self.assertEqual(push_cmd[push_cmd.index("--timeout") + 1], "900")
            self.assertEqual(push_cmd[push_cmd.index("--accelerator") + 1], "NvidiaTeslaT4")
            self.assertTrue(out["kernel_id"].startswith("alice/recursor-smoke-test-1-"))

            batch_dir = tmp / "batches" / "smoke-test-1"
            self.assertTrue((batch_dir / "batch.json").is_file())
            self.assertTrue((batch_dir / "job.json").is_file())
            self.assertTrue((batch_dir / "generated.json").is_file())
            self.assertTrue((batch_dir / "result.json").is_file())
            for artifact in ("batch.json", "job.json", "generated.json", "result.json"):
                self.assertNotIn(secret_key, (batch_dir / artifact).read_text(encoding="utf-8"))

            with Store(db_path) as store:
                runs = store.runs()
                self.assertEqual(len(runs), 1)
                self.assertNotIn(secret_key, json.dumps(runs[0]))
                kinds = [e["kind"] for e in store.events(runs[0]["run_id"])]
                self.assertEqual(
                    kinds,
                    [
                        "inference_started",
                        "inference_completed",
                        "batch_persisted",
                        "kaggle_push_started",
                        "batch_completed",
                    ],
                )
                usage = store.gpu_usage()
                self.assertEqual(usage["pending_count"], 0)
                self.assertEqual(usage["settled_count"], 1)
                self.assertGreaterEqual(usage["settled_seconds"], 12.5)

            # Budget limit enforcement before submit
            with patch.dict(os.environ, env, clear=False):
                with patch("urllib.request.urlopen", side_effect=fake_urlopen):
                    with patch("subprocess.run", side_effect=AssertionError("must not push when over budget")):
                        rc_over, out_over, _ = _run_cli(
                            [
                                "--root",
                                str(REPO_ROOT),
                                "--db",
                                str(db_path),
                                "--budget-limit",
                                "100",
                                "run",
                                "smoke",
                                "--timeout",
                                "200",
                                "--poll-seconds",
                                "0",
                            ]
                        )
            self.assertEqual(rc_over, cli.EXIT_BUDGET_EXCEEDED)
            self.assertFalse(out_over["ok"])
            self.assertEqual(out_over["error_type"], "BudgetExceededError")

    def test_validate_23_cases_with_generated_json(self) -> None:
        generated_source = (
            "#include <cuda_runtime.h>\n"
            '#include "k_backgroundSubtraction.h"\n'
            "__global__ void k_backgroundSubtraction(float* a, float* b, float* c, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < n) c[i] = a[i] - b[i];\n"
            "}\n"
        )
        captured_batch: dict[str, object] = {}

        def fake_kaggle(cmd, **kwargs):
            if cmd[:3] == ["kaggle", "kernels", "push"]:
                pkg_dir = Path(cmd[cmd.index("-p") + 1])
                script_text = (pkg_dir / "kernel.py").read_text(encoding="utf-8")
                batch_line = [ln for ln in script_text.splitlines() if ln.startswith("EMBEDDED_BATCH_JSON = ")][0]
                captured_batch["value"] = json.loads(eval(batch_line.split(" = ", 1)[1]))  # noqa: S307
                return subprocess.CompletedProcess(cmd, 0, stdout="pushed", stderr="")
            if cmd[:3] == ["kaggle", "kernels", "status"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=f'{cmd[3]} has status "complete"', stderr="")
            if cmd[:3] == ["kaggle", "kernels", "output"]:
                out_dir = Path(cmd[cmd.index("-p") + 1])
                out_dir.mkdir(parents=True, exist_ok=True)
                result = _build_mock_result(captured_batch["value"], elapsed_seconds=45.0)
                (out_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="downloaded", stderr="")
            raise AssertionError(f"unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            gen_path = tmp / "generated.json"
            gen_path.write_text(json.dumps({"source": generated_source, "provider": "openai", "model": "gpt-4o"}))
            db_path = tmp / "val23.db"
            env = {"KAGGLE_KERNEL_ID": "alice/recursor-day1"}
            with patch.dict(os.environ, env, clear=False):
                with patch("urllib.request.urlopen", side_effect=AssertionError("must not call Backboard")):
                    with patch("subprocess.run", side_effect=fake_kaggle):
                        rc, out, _ = _run_cli(
                            [
                                "--root",
                                str(REPO_ROOT),
                                "--db",
                                str(db_path),
                                "run",
                                "validate",
                                "--include-smoke",
                                "--generated-json",
                                str(gen_path),
                                "--poll-seconds",
                                "0",
                            ]
                        )

        self.assertEqual(rc, cli.EXIT_OK)
        self.assertTrue(out["ok"])
        self.assertEqual(out["summary"]["case_count"], 23)
        self.assertEqual(out["reference_summary"]["total"], 20)
        self.assertTrue(out["smoke"]["smoke_passed"])

    def test_resume_no_repeat_submission_and_report(self) -> None:
        generated_source = (
            "#include <cuda_runtime.h>\n"
            '#include "k_backgroundSubtraction.h"\n'
            "__global__ void k_backgroundSubtraction(float* a, float* b, float* c, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < n) c[i] = a[i] - b[i];\n"
            "}\n"
        )
        captured_batch: dict[str, object] = {}

        def fake_kaggle_timeout_during_poll(cmd, **kwargs):
            if cmd[:3] == ["kaggle", "kernels", "push"]:
                pkg_dir = Path(cmd[cmd.index("-p") + 1])
                script_text = (pkg_dir / "kernel.py").read_text(encoding="utf-8")
                batch_line = [ln for ln in script_text.splitlines() if ln.startswith("EMBEDDED_BATCH_JSON = ")][0]
                captured_batch["value"] = json.loads(eval(batch_line.split(" = ", 1)[1]))  # noqa: S307
                return subprocess.CompletedProcess(cmd, 0, stdout="pushed", stderr="")
            if cmd[:3] == ["kaggle", "kernels", "status"]:
                raise subprocess.TimeoutExpired(cmd, 30)
            raise AssertionError(f"unexpected cmd: {cmd}")

        resume_calls: list[list[str]] = []

        def fake_kaggle_resume(cmd, **kwargs):
            resume_calls.append(cmd)
            if cmd[:3] == ["kaggle", "kernels", "push"]:
                raise AssertionError("resume MUST NOT re-push")
            if cmd[:3] == ["kaggle", "kernels", "status"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=f'{cmd[3]} has status "complete"', stderr="")
            if cmd[:3] == ["kaggle", "kernels", "output"]:
                out_dir = Path(cmd[cmd.index("-p") + 1])
                out_dir.mkdir(parents=True, exist_ok=True)
                result = _build_mock_result(captured_batch["value"], elapsed_seconds=18.25)
                (out_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="downloaded", stderr="")
            raise AssertionError(f"unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            gen_path = tmp / "generated.json"
            gen_path.write_text(json.dumps({"source": generated_source, "provider": "openai", "model": "gpt-4o"}))
            db_path = tmp / "resume.db"
            env = {"KAGGLE_KERNEL_ID": "alice/recursor-day1"}

            # Step 1: initial submit times out during status polling.
            with patch.dict(os.environ, env, clear=False):
                with patch("subprocess.run", side_effect=fake_kaggle_timeout_during_poll):
                    rc1, out1, _ = _run_cli(
                        [
                            "--root",
                            str(REPO_ROOT),
                            "--db",
                            str(db_path),
                            "run",
                            "smoke",
                            "--batch-id",
                            "smoke-resume-1",
                            "--generated-json",
                            str(gen_path),
                            "--timeout",
                            "300",
                            "--poll-seconds",
                            "0",
                        ]
                    )
            self.assertEqual(rc1, cli.EXIT_KAGGLE_TIMEOUT)
            self.assertFalse(out1["ok"])

            with Store(db_path) as store:
                self.assertEqual(store.batches(), [])
                usage_before = store.gpu_usage()
                self.assertEqual(usage_before["pending_count"], 1)
                self.assertAlmostEqual(usage_before["reserved_seconds"], 300.0)

            # Step 2: resume collects status/output only (no push) and settles budget.
            with patch("subprocess.run", side_effect=fake_kaggle_resume):
                rc2, out2, _ = _run_cli(
                    [
                        "--root",
                        str(REPO_ROOT),
                        "--db",
                        str(db_path),
                        "resume",
                        "--batch-id",
                        "smoke-resume-1",
                        "--poll-seconds",
                        "0",
                    ]
                )
            self.assertEqual(rc2, cli.EXIT_OK)
            self.assertTrue(out2["ok"])
            self.assertTrue(out2["resumed"])
            self.assertFalse(out2["already_recorded"])
            self.assertEqual([c[:3] for c in resume_calls], [["kaggle", "kernels", "status"], ["kaggle", "kernels", "output"]])
            self.assertGreaterEqual(out2["settled_seconds"], 18.25)

            # Step 3: resuming again is idempotent with zero CLI calls.
            with patch("subprocess.run", side_effect=AssertionError("must not call kaggle when already recorded")):
                rc3, out3, _ = _run_cli(
                    [
                        "--root",
                        str(REPO_ROOT),
                        "--db",
                        str(db_path),
                        "resume",
                        "--batch-id",
                        "smoke-resume-1",
                    ]
                )
            self.assertEqual(rc3, cli.EXIT_OK)
            self.assertTrue(out3["already_recorded"])

            # Step 4: report shows recorded run and settled budget.
            rc4, out4, _ = _run_cli(["--root", str(REPO_ROOT), "--db", str(db_path), "report"])
            self.assertEqual(rc4, cli.EXIT_OK)
            self.assertEqual(out4["total_runs"], 1)
            self.assertEqual(out4["total_recorded_batches"], 1)
            self.assertEqual(out4["budget"]["settled_count"], 1)
            self.assertEqual(out4["budget"]["pending_count"], 0)
            self.assertGreaterEqual(out4["budget"]["settled_seconds"], 18.25)

    def test_local_env_loads_only_recognized_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / ".env").write_text(
                "BACKBOARD_API_KEY='fake-local-secret'\n"
                "BACKBOARD_PROVIDER=anthropic\n"
                "BACKBOARD_MODEL=claude-haiku-5-5\n"
                "UNRELATED_VARIABLE=ignored\n"
            )
            with patch.dict(os.environ, {"BACKBOARD_PROVIDER": "override"}, clear=True):
                cli._load_local_env(root)
                self.assertEqual(os.environ["BACKBOARD_API_KEY"], "fake-local-secret")
                self.assertEqual(os.environ["BACKBOARD_MODEL"], "claude-haiku-5-5")
                self.assertEqual(os.environ["BACKBOARD_PROVIDER"], "override")
                self.assertNotIn("UNRELATED_VARIABLE", os.environ)

    def test_doctor_credential_presence_never_leaks(self) -> None:
        secret_bb = "bb-doctor-secret-value"
        secret_kg = "kg-doctor-secret-value"
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "doc.db"
            with patch.dict(os.environ, {}, clear=True):
                with patch("shutil.which", return_value=None):
                    rc_bad, out_bad, _ = _run_cli(["--root", str(REPO_ROOT), "--db", str(db_path), "doctor"])
            self.assertEqual(rc_bad, cli.EXIT_ERROR)
            self.assertFalse(out_bad["ok"])
            self.assertIn("BACKBOARD_API_KEY", out_bad["missing"])

            env = {
                "BACKBOARD_API_KEY": secret_bb,
                "BACKBOARD_PROVIDER": "openai",
                "BACKBOARD_MODEL": "gpt-4o",
                "KAGGLE_KERNEL_ID": "alice/recursor-day1",
                "KAGGLE_KEY": secret_kg,
            }
            with patch.dict(os.environ, env, clear=True):
                with patch("shutil.which", return_value="/usr/bin/kaggle"):
                    rc_ok, out_ok, raw_ok = _run_cli(["--root", str(REPO_ROOT), "--db", str(db_path), "doctor"])
            self.assertEqual(rc_ok, cli.EXIT_OK)
            self.assertTrue(out_ok["ok"])
            self.assertTrue(out_ok["checks"]["backboard_api_key_present"])
            self.assertTrue(out_ok["checks"]["kaggle_credentials_present"])
            self.assertNotIn(secret_bb, raw_ok)
            self.assertNotIn(secret_kg, raw_ok)


if __name__ == "__main__":
    unittest.main()
