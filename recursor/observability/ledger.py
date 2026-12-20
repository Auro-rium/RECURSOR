"""Persistent per-request inference accounting in the experiment SQLite database."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import uuid


_CONTEXT = ContextVar("recursor_inference_context", default={})
_DIMENSIONS = ("run_id", "stage", "generation", "task_id", "strategy", "attempt_id")
_TOKEN_FIELDS = {
    "input_tokens": ("input_tokens", "prompt_tokens"),
    "output_tokens": ("output_tokens", "completion_tokens"),
    "total_tokens": ("total_tokens",),
    "cached_input_tokens": ("cached_input_tokens", "cache_read_input_tokens"),
    "cache_write_input_tokens": ("cache_write_input_tokens", "cache_creation_input_tokens"),
    "reasoning_tokens": ("reasoning_tokens", "thinking_tokens"),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def inference_context(**dimensions):
    unknown = set(dimensions) - set(_DIMENSIONS)
    if unknown:
        raise ValueError(f"Unknown inference telemetry dimensions: {sorted(unknown)}")
    token = _CONTEXT.set({**_CONTEXT.get(), **dimensions})
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def _token_value(usage: dict, names: tuple[str, ...]) -> int | None:
    for name in names:
        value = usage.get(name)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def _cost(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
        return float(value)
    return None


class UsageLedger:
    """Durable start/finish records, including requests that failed after billing."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS inference_usage (
                request_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, stage TEXT NOT NULL,
                generation INTEGER, task_id TEXT, strategy TEXT, attempt_id TEXT,
                provider TEXT NOT NULL, model TEXT NOT NULL, started_at TEXT NOT NULL,
                finished_at TEXT, status TEXT NOT NULL, input_tokens INTEGER,
                output_tokens INTEGER, total_tokens INTEGER, cached_input_tokens INTEGER,
                cache_write_input_tokens INTEGER, reasoning_tokens INTEGER, cost_usd REAL,
                cost_source TEXT, billed_cost_usd REAL, billing_date TEXT, credit_type TEXT,
                elapsed_seconds REAL, error_type TEXT, message_id TEXT, thread_id TEXT,
                prompt_sha256 TEXT
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS inference_usage_run ON inference_usage(run_id, stage, generation)")
            db.execute("CREATE INDEX IF NOT EXISTS inference_usage_message ON inference_usage(message_id)")

    @contextmanager
    def _connection(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def start(self, provider: str, model: str, prompt: str, *, request_id: str | None = None,
              started_at: str | None = None, context: dict | None = None) -> str:
        dimensions = {**_CONTEXT.get(), **(context or {})}
        identity = request_id or uuid.uuid4().hex
        with self._connection() as db:
            db.execute("""INSERT OR IGNORE INTO inference_usage
                (request_id, run_id, stage, generation, task_id, strategy, attempt_id,
                 provider, model, started_at, status, prompt_sha256)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'started', ?)""",
                       (identity, dimensions.get("run_id") or "unassigned", dimensions.get("stage") or "uncategorized",
                        dimensions.get("generation"), dimensions.get("task_id"), dimensions.get("strategy"),
                        dimensions.get("attempt_id"), provider, model, started_at or utc_now(),
                        hashlib.sha256(prompt.encode("utf-8")).hexdigest() if prompt else None))
        return identity

    def finish(self, request_id: str, status: str, result: dict, *, elapsed_seconds: float,
               error_type: str | None = None, finished_at: str | None = None) -> None:
        if status not in {"completed", "error"}:
            raise ValueError("Inference status must be completed or error")
        usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
        tokens = {key: _token_value(usage, aliases) for key, aliases in _TOKEN_FIELDS.items()}
        if tokens["total_tokens"] is None and tokens["input_tokens"] is not None and tokens["output_tokens"] is not None:
            tokens["total_tokens"] = tokens["input_tokens"] + tokens["output_tokens"]
        cost = _cost(usage.get("cost_usd"))
        with self._connection() as db:
            db.execute("""UPDATE inference_usage SET status=?, finished_at=?, elapsed_seconds=?, error_type=?,
                       provider=COALESCE(?,provider), model=COALESCE(?,model), message_id=?, thread_id=?,
                       input_tokens=?, output_tokens=?, total_tokens=?, cached_input_tokens=?,
                       cache_write_input_tokens=?, reasoning_tokens=?, cost_usd=?,
                       cost_source=COALESCE(?,cost_source) WHERE request_id=? AND status='started'""",
                       (status, finished_at or utc_now(), elapsed_seconds, error_type,
                        result.get("provider"), result.get("model"), result.get("message_id"), result.get("thread_id"),
                        *tokens.values(), cost, "provider_reported" if cost is not None else None, request_id))

    def rows(self) -> list[dict]:
        with self._connection() as db:
            return [dict(row) for row in db.execute("SELECT * FROM inference_usage ORDER BY started_at, request_id")]

    def record_billing(self, request_id: str, billing: dict) -> None:
        amount = _cost(billing.get("amount_deducted_usd"))
        if amount is None:
            raise ValueError("Billing event must include a finite nonnegative charge")
        with self._connection() as db:
            db.execute("""UPDATE inference_usage SET billed_cost_usd=?, billing_date=?, credit_type=?,
                        cached_input_tokens=COALESCE(?,cached_input_tokens),
                        cache_write_input_tokens=COALESCE(?,cache_write_input_tokens),
                        cost_source=CASE WHEN cost_usd IS NULL THEN 'billing_reconciled' ELSE cost_source END
                        WHERE request_id=?""",
                       (amount, billing.get("date") or billing.get("billing_date"), billing.get("credit_type"),
                        _token_value(billing, ("cached_input_tokens",)),
                        _token_value(billing, ("cache_write_input_tokens",)), request_id))

    def sync_billing(self, api_key: str) -> dict:
        """Reconcile provider invoices against local calls using exact tokens and time."""
        from recursor.observability.billing import fetch_usage, reconcile

        rows = self.rows()
        matches = {}
        for model in sorted({row["model"] for row in rows if row["finished_at"]}):
            group = [row for row in rows if row["model"] == model and row["finished_at"]]
            times = [datetime.fromisoformat(row["finished_at"]).astimezone(timezone.utc) for row in group]
            start = (min(times) - timedelta(minutes=5)).date().isoformat()
            end = (max(times) + timedelta(minutes=5)).date().isoformat()
            matches.update(reconcile(group, fetch_usage(api_key, start, end, model)))
        for request_id, match in matches.items():
            if _cost(match.get("amount_deducted_usd")) is not None:
                self.record_billing(request_id, match)
        refreshed = self.rows()
        known = [row for row in refreshed if row["billed_cost_usd"] is not None]
        return {"requests": len(refreshed), "matched_this_sync": len(matches), "billed_cost_calls": len(known),
                "missing_billed_cost_calls": len(refreshed) - len(known),
                "billed_cost_usd": math.fsum(row["billed_cost_usd"] for row in known) if known else None}

    def import_history(self, root: Path) -> int:
        """Backfill immutable Day 1/2 checkpoints without calling inference again."""
        paths = [
            (root / "runs/gpt4o-qualification.json", "day1", "qualification", "CUDA/102", None, None),
            (root / "runs/generated.json", "day1-haiku", "smoke", "CUDA/102", None, None),
        ]
        paths += [(p, "day2-baseline", "baseline_generation", None, 0, None)
                  for p in sorted((root / "runs/day2/generation").glob("*.json"))]
        rows = self.rows()
        existing = {row["message_id"] for row in rows if row["message_id"]}
        identities = {row["request_id"] for row in rows}
        imported = 0
        for path, run_id, stage, task_id, generation, strategy in paths:
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            message_id = data.get("message_id")
            identity = "history:" + (message_id or hashlib.sha256(str(path.relative_to(root)).encode()).hexdigest())
            if message_id in existing or identity in identities:
                continue
            finished = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
            elapsed = float(data.get("elapsed_seconds") or 0)
            self.start(data["provider"], data["model"], data.get("prompt") or "", request_id=identity,
                       started_at=(finished - timedelta(seconds=elapsed)).isoformat(), context={
                           "run_id": run_id, "stage": stage, "generation": generation,
                           "task_id": data.get("task_id") or task_id, "strategy": data.get("strategy") or strategy,
                           "attempt_id": data.get("case_id"),
                       })
            self.finish(identity, "error" if data.get("status") == "inference_error" else "completed", data,
                        elapsed_seconds=elapsed, error_type="historical_inference_error" if data.get("status") == "inference_error" else None,
                        finished_at=finished.isoformat())
            imported += 1
        return imported
