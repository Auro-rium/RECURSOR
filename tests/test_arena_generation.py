"""Mocked unit tests for recursor.arena.generation (no live API or network calls)."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recursor import benchmarks
from recursor.arena import generation as arena_generation  # noqa: E402
from recursor.inference import BackboardClient  # noqa: E402
from recursor.storage import Store  # noqa: E402

DEV_TASK_IDS = [
    "CUDA/185",
    "CUDA/207",
    "CUDA/115",
    "CUDA/134",
    "CUDA/189",
    "CUDA/90",
    "CUDA/168",
    "CUDA/120",
    "CUDA/14",
    "CUDA/121",
    "CUDA/231",
    "CUDA/20",
]

HELDOUT_TASK_IDS = [
    "CUDA/172",
    "CUDA/22",
    "CUDA/136",
    "CUDA/99",
    "CUDA/126",
    "CUDA/106",
    "CUDA/124",
    "CUDA/114",
]

ATTEMPT_SCHEMA_KEYS = {
    "case_id",
    "task_id",
    "strategy",
    "status",
    "prompt_sha256",
    "prompt",
    "source",
    "provider",
    "model",
    "message_id",
    "thread_id",
    "usage",
    "elapsed_seconds",
    "error",
}


def _fake_manifest() -> dict:
    tasks = [{"task_id": tid, "split": "development"} for tid in DEV_TASK_IDS]
    tasks.extend({"task_id": tid, "split": "heldout"} for tid in HELDOUT_TASK_IDS)
    return {
        "schema_version": 2,
        "version": "v2",
        "tasks": tasks,
    }


def _fake_prompt_for(task_id: str, root: Path = benchmarks.ROOT, *, allow_smoke: bool = False) -> str:
    if task_id not in DEV_TASK_IDS:
        raise ValueError("Task is not in development split")
    return (
        f"Implement the CUDA task {task_id} in a complete solution.cu source file.\n"
        f"File: include/task_{task_id.split('/')[1]}.h\n"
        f"void kernel_entry(float* out, int n);"
    )


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False


class ArenaGenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.root = self.tmp_path / "repo"
        self.root.mkdir()
        self.run_dir = self.tmp_path / "runs" / "day2"
        self.db_path = self.tmp_path / "runs" / "recursor.sqlite"
        self.store = Store(self.db_path)
        self.api_key = "test-backboard-secret-never-persist"
        self.client = BackboardClient(
            api_key=self.api_key,
            provider="anthropic",
            model="claude-haiku-5-5",
            timeout=30.0,
        )

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_generates_36_attempts_with_fresh_threads_artifacts_and_store_event(self) -> None:
        lock = threading.Lock()
        captured_bodies: list[dict[str, object]] = []
        requested_prompt_tasks: list[str] = []

        def tracked_prompt_for(task_id: str, root: Path = benchmarks.ROOT, *, allow_smoke: bool = False) -> str:
            requested_prompt_tasks.append(task_id)
            return _fake_prompt_for(task_id, root=root, allow_smoke=allow_smoke)

        def fake_urlopen(req: object, timeout: float | None = None) -> _FakeHTTPResponse:
            body = json.loads(req.data.decode("utf-8"))
            with lock:
                idx = len(captured_bodies) + 1
                captured_bodies.append(body)
            return _FakeHTTPResponse(
                {
                    "status": "COMPLETED",
                    "content": (
                        "```cuda\n"
                        "#include <cuda_runtime.h>\n"
                        f"__global__ void cand_{idx}(float* x) {{ x[threadIdx.x] = {idx}.0f; }}\n"
                        "```\n"
                    ),
                    "message_id": f"msg-{idx}",
                    "thread_id": f"thr-{idx}",
                    "model_provider": "anthropic",
                    "model_name": "claude-haiku-5-5",
                    "input_tokens": 100 + idx,
                    "output_tokens": 50 + idx,
                    "total_tokens": 150 + 2 * idx,
                }
            )

        with (
            patch.object(benchmarks, "prepare", return_value=_fake_manifest()),
            patch.object(benchmarks, "prompt_for", side_effect=tracked_prompt_for),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            attempts = arena_generation.generate_baseline(
                self.root,
                self.run_dir,
                self.client,
                self.store,
                run_id="day2-baseline",
                max_workers=3,
            )

        self.assertEqual(requested_prompt_tasks, DEV_TASK_IDS)
        self.assertEqual(len(attempts), 36)
        self.assertEqual(len(captured_bodies), 36)

        # Fresh Backboard thread, pinned model, memory/web_search off.
        for body in captured_bodies:
            self.assertEqual(body["llm_provider"], "anthropic")
            self.assertEqual(body["model_name"], "claude-haiku-5-5")
            self.assertEqual(body["memory"], "off")
            self.assertEqual(body["web_search"], "off")
            self.assertEqual(body["stream"], False)
            self.assertNotIn("thread_id", body)

        expected_ids = sorted(
            f"candidate-{tid.split('/')[1]}-{strategy}"
            for tid in DEV_TASK_IDS
            for strategy in ("direct", "memory", "parallel")
        )
        self.assertEqual([a["case_id"] for a in attempts], expected_ids)

        prompts_by_task: dict[str, set[str]] = {}
        for attempt in attempts:
            self.assertEqual(set(attempt.keys()), ATTEMPT_SCHEMA_KEYS)
            self.assertEqual(attempt["status"], "generated")
            self.assertEqual(attempt["provider"], "anthropic")
            self.assertEqual(attempt["model"], "claude-haiku-5-5")
            self.assertIsNone(attempt["error"])
            self.assertIsInstance(attempt["source"], str)
            self.assertTrue(attempt["source"].strip())
            self.assertEqual(
                attempt["prompt_sha256"],
                hashlib.sha256(attempt["prompt"].encode("utf-8")).hexdigest(),
            )
            self.assertIn(attempt["task_id"], DEV_TASK_IDS)
            self.assertNotIn("CUDA/102", attempt["prompt"])
            for heldout_id in HELDOUT_TASK_IDS:
                self.assertNotIn(heldout_id, attempt["prompt"])
            prompts_by_task.setdefault(attempt["task_id"], set()).add(attempt["prompt"])

            per_file = self.run_dir / "generation" / f"{attempt['case_id']}.json"
            self.assertTrue(per_file.is_file())
            self.assertEqual(json.loads(per_file.read_text(encoding="utf-8")), attempt)

        self.assertTrue(all(len(p) == 3 for p in prompts_by_task.values()))

        attempts_file = self.run_dir / "attempts.json"
        self.assertTrue(attempts_file.is_file())
        loaded_attempts = json.loads(attempts_file.read_text(encoding="utf-8"))
        self.assertEqual(loaded_attempts, attempts)
        self.assertNotIn(self.api_key, attempts_file.read_text(encoding="utf-8"))

        events = self.store.events("day2-baseline")
        self.assertEqual(len(events), 1)
        ev = events[0]
        self.assertEqual(ev["kind"], "generation_completed")
        payload = ev["payload"]
        self.assertEqual(payload["total_attempts"], 36)
        self.assertEqual(payload["generated_count"], 36)
        self.assertEqual(payload["error_count"], 0)
        self.assertEqual(payload["reused_count"], 0)
        self.assertEqual(payload["new_calls_count"], 36)
        self.assertEqual(payload["provider"], "anthropic")
        self.assertEqual(payload["model"], "claude-haiku-5-5")
        serialized_payload = json.dumps(payload)
        self.assertNotIn(self.api_key, serialized_payload)
        for item in payload["attempts"]:
            self.assertNotIn("prompt", item)
            self.assertNotIn("source", item)
            self.assertIn("prompt_sha256", item)
            self.assertIn("source_sha256", item)

    def test_reuses_generated_attempts_handles_and_retries_inference_error(self) -> None:
        fail_marker = "CUDA/185"
        fail_strategy = "Strategy (memory)"
        call_count = 0
        lock = threading.Lock()
        should_fail = True

        def fake_urlopen(req: object, timeout: float | None = None) -> _FakeHTTPResponse:
            nonlocal call_count
            body = json.loads(req.data.decode("utf-8"))
            prompt = str(body["content"])
            with lock:
                call_count += 1
                idx = call_count
            if should_fail and fail_marker in prompt and fail_strategy in prompt:
                raise urllib.error.HTTPError(
                    req.full_url,
                    502,
                    "Bad Gateway",
                    {},
                    io.BytesIO(f"Bad Gateway for key {self.api_key}".encode("utf-8")),
                )
            return _FakeHTTPResponse(
                {
                    "status": "COMPLETED",
                    "content": f"```cuda\n__global__ void k_{idx}() {{}}\n```",
                    "message_id": f"msg-{idx}",
                    "thread_id": f"thr-{idx}",
                    "model_provider": "anthropic",
                    "model_name": "claude-haiku-5-5",
                    "usage": {"total_tokens": 12},
                }
            )

        with (
            patch.object(benchmarks, "prepare", return_value=_fake_manifest()),
            patch.object(benchmarks, "prompt_for", side_effect=_fake_prompt_for),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            first = arena_generation.generate_baseline(
                self.root, self.run_dir, self.client, self.store, max_workers=3
            )

        self.assertEqual(call_count, 36)
        self.assertEqual(len(first), 36)
        failed = [a for a in first if a["case_id"] == "candidate-185-memory"][0]
        self.assertEqual(failed["status"], "inference_error")
        self.assertIsNone(failed["source"])
        self.assertIsNone(failed["message_id"])
        self.assertIsNone(failed["thread_id"])
        self.assertEqual(failed["usage"], {})
        self.assertIsInstance(failed["error"], str)
        self.assertIn("502", failed["error"])
        self.assertNotIn(self.api_key, failed["error"])
        self.assertEqual(sum(a["status"] == "generated" for a in first), 35)

        # Resume when transient inference failure clears: only 1 call should happen.
        should_fail = False
        call_count = 0
        with (
            patch.object(benchmarks, "prepare", return_value=_fake_manifest()),
            patch.object(benchmarks, "prompt_for", side_effect=_fake_prompt_for),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            second = arena_generation.generate_baseline(
                self.root, self.run_dir, self.client, self.store, max_workers=3
            )

        self.assertEqual(call_count, 1)
        self.assertEqual(sum(a["status"] == "generated" for a in second), 36)
        recovered = [a for a in second if a["case_id"] == "candidate-185-memory"][0]
        self.assertEqual(recovered["status"], "generated")
        self.assertIsNone(recovered["error"])
        self.assertIsNotNone(recovered["source"])

        # Third call with all 36 generated: zero duplicate model calls.
        call_count = 0
        with (
            patch.object(benchmarks, "prepare", return_value=_fake_manifest()),
            patch.object(benchmarks, "prompt_for", side_effect=_fake_prompt_for),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            third = arena_generation.generate_baseline(
                self.root, self.run_dir, self.client, self.store, max_workers=3
            )

        self.assertEqual(call_count, 0)
        self.assertEqual(third, second)
        last_event = self.store.events("day2-baseline")[-1]["payload"]
        self.assertEqual(last_event["reused_count"], 36)
        self.assertEqual(last_event["new_calls_count"], 0)

    def test_rejects_mismatched_client_or_existing_checkpoint(self) -> None:
        bad_model_client = BackboardClient("k", "anthropic", "claude-sonnet-4")
        with self.assertRaises(ValueError):
            arena_generation.generate_baseline(self.root, self.run_dir, bad_model_client, self.store)

        bad_provider_client = BackboardClient("k", "openrouter", "claude-haiku-5-5")
        with self.assertRaises(ValueError):
            arena_generation.generate_baseline(self.root, self.run_dir, bad_provider_client, self.store)

        for bad_workers in (0, 4, -1, True):
            with self.assertRaises(ValueError):
                arena_generation.generate_baseline(
                    self.root, self.run_dir, self.client, self.store, max_workers=bad_workers
                )

        gen_dir = self.run_dir / "generation"
        gen_dir.mkdir(parents=True, exist_ok=True)
        expected_prompt = arena_generation.build_strategy_prompt(_fake_prompt_for("CUDA/185"), "direct")
        expected_sha = hashlib.sha256(expected_prompt.encode("utf-8")).hexdigest()
        base_record = {
            "case_id": "candidate-185-direct",
            "task_id": "CUDA/185",
            "strategy": "direct",
            "status": "generated",
            "prompt_sha256": expected_sha,
            "prompt": expected_prompt,
            "source": "__global__ void ok() {}",
            "provider": "anthropic",
            "model": "claude-haiku-5-5",
            "message_id": "m1",
            "thread_id": "t1",
            "usage": {},
            "elapsed_seconds": 0.1,
            "error": None,
        }

        for mutated in (
            {**base_record, "model": "claude-sonnet-4"},
            {**base_record, "provider": "openai"},
            {**base_record, "prompt": expected_prompt + "\n// tampered"},
            {**base_record, "prompt_sha256": "0" * 64},
            {**base_record, "source": ""},
        ):
            (gen_dir / "candidate-185-direct.json").write_text(
                json.dumps(mutated), encoding="utf-8"
            )
            with (
                patch.object(benchmarks, "prepare", return_value=_fake_manifest()),
                patch.object(benchmarks, "prompt_for", side_effect=_fake_prompt_for),
                patch("urllib.request.urlopen", side_effect=AssertionError("must not call API")),
            ):
                with self.assertRaises(ValueError):
                    arena_generation.generate_baseline(
                        self.root, self.run_dir, self.client, self.store
                    )

    def test_rejects_mismatched_response_model_as_inference_error(self) -> None:
        def fake_urlopen(req: object, timeout: float | None = None) -> _FakeHTTPResponse:
            body = json.loads(req.data.decode("utf-8"))
            if "CUDA/185" in body["content"] and "Strategy (direct)" in body["content"]:
                return _FakeHTTPResponse(
                    {
                        "status": "COMPLETED",
                        "content": "```cuda\n__global__ void wrong() {}\n```",
                        "model_provider": "openai",
                        "model_name": "gpt-4o",
                    }
                )
            return _FakeHTTPResponse(
                {
                    "status": "COMPLETED",
                    "content": "```cuda\n__global__ void ok() {}\n```",
                    "model_provider": "anthropic",
                    "model_name": "claude-haiku-5-5",
                }
            )

        with (
            patch.object(benchmarks, "prepare", return_value=_fake_manifest()),
            patch.object(benchmarks, "prompt_for", side_effect=_fake_prompt_for),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            attempts = arena_generation.generate_baseline(
                self.root, self.run_dir, self.client, self.store, max_workers=2
            )

        bad = [a for a in attempts if a["case_id"] == "candidate-185-direct"][0]
        self.assertEqual(bad["status"], "inference_error")
        self.assertIsNone(bad["source"])
        self.assertIn("Mismatched model response", bad["error"])

    def test_concurrency_bounded_and_persistence_on_main_thread(self) -> None:
        main_thread = threading.main_thread()
        lock = threading.Lock()
        active = 0
        peak = 0
        persist_threads: list[threading.Thread] = []
        store_threads: list[threading.Thread] = []

        def fake_urlopen(req: object, timeout: float | None = None) -> _FakeHTTPResponse:
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(0.02)
                return _FakeHTTPResponse(
                    {
                        "status": "COMPLETED",
                        "content": "```cuda\n__global__ void ok() {}\n```",
                        "model_provider": "anthropic",
                        "model_name": "claude-haiku-5-5",
                    }
                )
            finally:
                with lock:
                    active -= 1

        orig_write = arena_generation._atomic_write_json
        orig_event = self.store.event

        def spy_write(path: Path, payload: object) -> None:
            persist_threads.append(threading.current_thread())
            orig_write(path, payload)

        def spy_event(run_id: str, kind: str, payload: dict) -> int:
            store_threads.append(threading.current_thread())
            return orig_event(run_id, kind, payload)

        # Pre-create run with day2-style config to verify preservation too.
        self.store.create_run("day2-baseline", {"kind": "development-baseline", "custom": True})

        with (
            patch.object(benchmarks, "prepare", return_value=_fake_manifest()),
            patch.object(benchmarks, "prompt_for", side_effect=_fake_prompt_for),
            patch.object(arena_generation, "_atomic_write_json", side_effect=spy_write),
            patch.object(self.store, "event", side_effect=spy_event),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            attempts = arena_generation.generate_baseline(
                self.root, self.run_dir, self.client, self.store, max_workers=3
            )

        self.assertEqual(len(attempts), 36)
        self.assertGreaterEqual(peak, 2)
        self.assertLessEqual(peak, 3)
        self.assertEqual(len(persist_threads), 37)  # 36 per-attempt + 1 attempts.json
        self.assertTrue(all(t is main_thread for t in persist_threads))
        self.assertEqual(store_threads, [main_thread])
        self.assertEqual(self.store.runs()[0]["config"], {"kind": "development-baseline", "custom": True})

    def test_redacts_secret_even_if_client_raises_unredacted_exception(self) -> None:
        def exploding_generate(prompt: str) -> dict:
            if "CUDA/185" in prompt and "Strategy (parallel)" in prompt:
                raise RuntimeError(f"upstream error with {self.api_key}")
            return {
                "source": "__global__ void ok() {}",
                "provider": "anthropic",
                "model": "claude-haiku-5-5",
                "message_id": "m1",
                "thread_id": "t1",
                "usage": {},
                "elapsed_seconds": 0.01,
            }

        with (
            patch.object(benchmarks, "prepare", return_value=_fake_manifest()),
            patch.object(benchmarks, "prompt_for", side_effect=_fake_prompt_for),
            patch.object(self.client, "generate", side_effect=exploding_generate),
        ):
            attempts = arena_generation.generate_baseline(
                self.root, self.run_dir, self.client, self.store, max_workers=2
            )

        err_case = [a for a in attempts if a["case_id"] == "candidate-185-parallel"][0]
        self.assertEqual(err_case["status"], "inference_error")
        self.assertNotIn(self.api_key, err_case["error"])
        self.assertIn("[REDACTED]", err_case["error"])


if __name__ == "__main__":
    unittest.main()
