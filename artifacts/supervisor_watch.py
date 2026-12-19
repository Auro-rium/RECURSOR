"""One bounded, read-only wait for the RECURSOR Day 1 supervisor."""
from pathlib import Path
import json
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "runs/day1-status.json"
JOBS = (
    ("probe", "probe.json"),
    ("validation", "result.json"),
    ("haiku-smoke", "result.json"),
    ("hard-validation", "result.json"),
)
TERMINAL = {"complete", "error", "failed", "cancelled", "canceled", "cancelacknowledged", "cancel_acknowledged"}
FAILURE_TERMINAL = TERMINAL - {"complete"}


def _status_path(root: Path | None = None) -> Path:
    if root is not None:
        return Path(root) / "runs/day1-status.json"
    default_status = Path(__file__).resolve().parents[1] / "runs/day1-status.json"
    if STATUS != default_status:
        return STATUS
    return ROOT / "runs/day1-status.json"


def snapshot(root: Path | None = None):
    base = ROOT if root is None else Path(root)
    status_path = _status_path(root)
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    result = {"status": status, "collector_running": False}
    collector = subprocess.run(["pgrep", "-f", r"python3( -u)? artifacts/collect_day1\.py"],
                               capture_output=True, text=True, timeout=5)
    result["collector_running"] = collector.returncode == 0
    result["jobs"] = {}
    for name, filename in JOBS:
        path = base / "runs" / name / "output" / filename
        if path.is_file():
            data = json.loads(path.read_text())
            if name == "probe":
                result["jobs"][name] = {"nvidia_smi": data.get("nvidia_smi"), "nvcc": data.get("nvcc"),
                                        "compile_exit": data.get("compile", {}).get("returncode"),
                                        "execute_exit": data.get("execution", {}).get("returncode")}
            else:
                result["jobs"][name] = [{"id": r["case_id"], "status": r["status"],
                                         "median_ms": r.get("median_ms"), "samples": len(r.get("timing_samples_ms", [])),
                                         "failure": (r.get("compile_log") or r.get("test_log") or r.get("benchmark_log") or "")[-800:] if r["status"] not in {"correct", "compile_error", "incorrect"} else ""}
                                        for r in data.get("results", [])]
    hard_batch_path = base / "runs/hard-validation/batch.json"
    if hard_batch_path.is_file():
        hard_batch = json.loads(hard_batch_path.read_text())
        result["expected_hard_refs"] = [
            c["case_id"] for c in hard_batch.get("cases", [])
            if str(c.get("case_id", "")).startswith("reference-")
        ]
    return result


def done(state):
    status = state.get("status", {})
    jobs = state.get("jobs", {})
    for name, _ in JOBS:
        if status.get(name) in FAILURE_TERMINAL:
            continue
        if not status.get(name + "_recorded"):
            return False
        if name in {"validation", "haiku-smoke"} and not jobs.get(name):
            return False
        if name == "hard-validation":
            returned_ids = {r.get("id") for r in jobs.get("hard-validation", [])}
            expected = state.get("expected_hard_refs")
            if expected is not None:
                if not set(expected).issubset(returned_ids):
                    return False
            elif not any(str(rid).startswith("reference-") for rid in returned_ids):
                return False
    return True


if __name__ == "__main__":
    start = snapshot()
    deadline = time.monotonic() + 45
    state = start
    while not done(state) and state["collector_running"] and time.monotonic() < deadline:
        time.sleep(5)
        state = snapshot()
        if state != start:
            break
    print(json.dumps(state, indent=2))
