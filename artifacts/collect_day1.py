"""Collect Day 1 Kaggle GPU jobs and submit deferred jobs without duplicate pushes."""
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recursor.kaggle_worker import KaggleWorkerError, parse_kernel_status, verify_batch_result
from recursor.storage import Store

try:
    from artifacts.build_report import main as build_report
except ModuleNotFoundError:
    from build_report import main as build_report

JOBS = {
    "probe": ("auroriumnexus/recursor-day-1-probe", "probe.json", "day1-probe", 600),
    "validation": ("auroriumnexus/recursor-day1-validation", "result.json", "day1-validation", 1800),
    "haiku-smoke": ("auroriumnexus/recursor-day1-haiku-smoke", "result.json", "day1-haiku-smoke", 600),
    "hard-validation": ("auroriumnexus/recursor-day1-hard-validation", "result.json", "day1-hard-validation", 1500),
}
TERMINAL = {"complete", "error", "failed", "cancelled", "canceled", "cancelacknowledged", "cancel_acknowledged"}
KNOWN_STATUSES = TERMINAL | {"queued", "running", "new", "cancelrequested", "cancel_requested"}
SUBMITTED_KEYS = {"haiku-smoke": "haiku_submitted", "hard-validation": "hard_validation_submitted"}
_TRANSIENT_MARKERS = ("timeout", "timed out", "connection", "500", "502", "503", "504", "429", "temporary")


def call(args):
    proc = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=75, check=False)
    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, proc.args, output=proc.stdout, stderr=proc.stderr)
    return proc.stdout if proc.stdout and proc.stdout.strip() else combined


def _run_id_for(name: str, root: Path = ROOT) -> str:
    if name == "haiku-smoke":
        return "day1-haiku"
    if name == "hard-validation":
        job_path = root / "runs" / name / "job.json"
        if job_path.is_file():
            try:
                job_meta = json.loads(job_path.read_text())
                explicit = job_meta.get("run_id") if isinstance(job_meta, dict) else None
                if isinstance(explicit, str) and explicit.strip():
                    return explicit.strip()
            except (OSError, json.JSONDecodeError):
                pass
        return "day1-haiku"
    return "day1"


def _has_free_slot(name: str, statuses: dict) -> bool:
    if name == "haiku-smoke":
        return any(statuses.get(n) in TERMINAL for n in ("probe", "validation"))
    if name == "hard-validation":
        haiku_ready = bool(statuses.get("haiku_submitted")) or statuses.get("haiku-smoke") in TERMINAL
        if not haiku_ready:
            return False
        prior_terminal = any(statuses.get(n) in TERMINAL for n in ("probe", "validation", "haiku-smoke"))
        if not prior_terminal:
            return False
        active_prior = 0
        for prior in ("probe", "validation"):
            val = statuses.get(prior)
            if val is not None and val not in TERMINAL:
                active_prior += 1
        haiku_val = statuses.get("haiku-smoke")
        if (statuses.get("haiku_submitted") or haiku_val is not None) and haiku_val not in TERMINAL:
            active_prior += 1
        return active_prior < 2
    return True


def _lookup_existing_status(kernel: str) -> tuple[str, str | None]:
    """Return ('exists', status), ('missing', None), or ('unknown', reason) before pushing."""
    try:
        output = call(["kernels", "status", kernel])
    except subprocess.CalledProcessError as exc:
        msg = "\n".join(str(part) for part in (exc.output, exc.stderr, exc) if part).lower()
        if any(marker in msg for marker in _TRANSIENT_MARKERS):
            return "unknown", msg.strip() or "transient status error"
        if "404" in msg or "not found" in msg or "does not exist" in msg or not msg.strip():
            return "missing", None
        return "unknown", msg.strip()
    except (subprocess.SubprocessError, OSError) as exc:
        return "unknown", str(exc)

    try:
        parsed = parse_kernel_status(output)
    except KaggleWorkerError as exc:
        lower = output.lower()
        if "404" in lower or "not found" in lower or "does not exist" in lower:
            return "missing", None
        return "unknown", str(exc)

    if parsed in KNOWN_STATUSES:
        return "exists", parsed
    return "unknown", f"unexpected status: {parsed!r}"


def _ensure_submitted(name: str, kernel: str, batch_id: str, cap: int, run_id: str,
                      statuses: dict, status_path: Path, db: Store) -> bool:
    submitted_key = SUBMITTED_KEYS[name]
    if statuses.get(submitted_key):
        return True

    pkg_dir = ROOT / "runs" / name / "package"
    if not pkg_dir.is_dir():
        statuses[name] = "waiting for package"
        print(name, statuses[name], flush=True)
        return False

    if not _has_free_slot(name, statuses):
        statuses[name] = "waiting for GPU slot"
        print(name, statuses[name], flush=True)
        return False

    # Look up remote status before pushing so restarts never duplicate an already-pushed job.
    lookup_state, existing_status = _lookup_existing_status(kernel)
    if lookup_state == "exists":
        statuses[submitted_key] = True
        statuses[name] = existing_status
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(statuses, indent=2) + "\n")
        db.event(run_id, "kaggle_status", {"batch_id": batch_id, "kernel_id": kernel,
                                            "status": existing_status, "recovered_on_restart": True})
        return True
    if lookup_state == "unknown":
        print(f"{name} pre-push status lookup deferred: {existing_status}", flush=True)
        return False

    try:
        response = call(["kernels", "push", "-p", str(pkg_dir), "--timeout", str(cap), "--accelerator", "NvidiaTeslaT4"])
    except (subprocess.SubprocessError, OSError, RuntimeError) as exc:
        print(f"{name} submission failed:", exc, flush=True)
        return False

    lower_resp = response.lower()
    if "kernel push error" in lower_resp or "successfully pushed" not in lower_resp:
        print(f"{name} submission deferred:", response.strip(), flush=True)
        statuses[name] = "waiting for GPU slot"
        return False

    statuses[submitted_key] = True
    statuses[name] = "queued"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(statuses, indent=2) + "\n")
    db.event(run_id, "kaggle_submitted", {"batch_id": batch_id, "kernel_id": kernel, "timeout_seconds": cap})
    return True


def collect():
    status_path = ROOT / "runs/day1-status.json"
    statuses = json.loads(status_path.read_text()) if status_path.exists() else {}
    with Store(ROOT / "runs/recursor.sqlite") as db:
        existing_runs = {r["run_id"] for r in db.runs()}
        for name, (kernel, filename, batch_id, cap) in JOBS.items():
            run_id = _run_id_for(name, ROOT)
            if run_id not in existing_runs:
                db.create_run(run_id, {"kind": name, "kernel_id": kernel})
                existing_runs.add(run_id)
            if name in SUBMITTED_KEYS and not _ensure_submitted(name, kernel, batch_id, cap, run_id, statuses, status_path, db):
                continue
            target = ROOT / "runs" / name / "output" / filename
            try:
                status = parse_kernel_status(call(["kernels", "status", kernel]))
                changed = statuses.get(name) != status
                statuses[name] = status
                if changed:
                    db.event(run_id, "kaggle_status", {"batch_id": batch_id, "kernel_id": kernel, "status": status})
                if status == "complete" and not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    call(["kernels", "output", kernel + "/1", "-p", str(target.parent), "--file-pattern", "^" + filename.replace(".", r"\.") + "$"])
                if status == "complete" and target.exists() and not statuses.get(name + "_recorded"):
                    data = json.loads(target.read_text())
                    if name in {"validation", "haiku-smoke", "hard-validation"}:
                        batch = json.loads((ROOT / "runs" / name / "batch.json").read_text())
                        verify_batch_result(batch, data)
                        db.record_batch(run_id, batch, data)
                    # Kaggle CLI does not report allocated billing duration. Charge
                    # the full submitted timeout conservatively; separately record measured runner elapsed.
                    db.settle_gpu(batch_id, cap)
                    db.event(run_id, "gpu_result_collected", {"batch_id": batch_id,
                             "runner_elapsed_seconds": data.get("elapsed_seconds"), "budget_charge_seconds": cap})
                    statuses[name + "_recorded"] = True
                print(name, status, flush=True)
            except (subprocess.SubprocessError, OSError, ValueError, RuntimeError) as exc:
                print(f"{name}: collection error: {exc}", flush=True)
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(statuses, indent=2) + "\n")
    build_report(root=ROOT)
    return statuses


if __name__ == "__main__":
    interval = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    while True:
        state = collect()
        if not interval or all((state.get(n) in TERMINAL - {"complete"}) or state.get(n + "_recorded") for n in JOBS):
            break
        time.sleep(interval)
