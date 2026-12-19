"""Transactional WAL-mode SQLite persistence for RECURSOR runs, events, batches, and GPU budget."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterator

DEFAULT_GPU_LIMIT_SECONDS: float = 7200.0

ALLOWED_CASE_STATUSES: frozenset[str] = frozenset(
    {"compile_error", "incorrect", "correct", "timeout", "error"}
)

_FORBIDDEN_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "model_key",
        "secret",
        "secret_key",
        "access_key",
        "private_key",
        "auth_token",
        "access_token",
        "refresh_token",
        "bearer_token",
        "password",
        "passwd",
        "credentials",
        "credential",
        "kaggle_key",
        "backboard_key",
        "backboard_api_key",
    }
)

_FORBIDDEN_CONFIG_SUFFIXES: tuple[str, ...] = (
    "_api_key",
    "_apikey",
    "_model_key",
    "_secret_key",
    "_private_key",
    "_access_key",
    "_access_token",
    "_auth_token",
    "_refresh_token",
    "_bearer_token",
    "_password",
    "_passwd",
)

_EPSILON = 1e-12


class BudgetExceededError(RuntimeError, ValueError):
    """Raised when a GPU reservation would exceed the configured budget limit."""


class SourceIntegrityError(ValueError):
    """Raised when candidate source SHA-256 or batch/result correlation fails."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _validate_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _validate_finite_float(
    value: Any,
    field_name: str,
    *,
    allow_zero: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{field_name} must be finite")
    if allow_zero:
        if num < 0.0:
            raise ValueError(f"{field_name} must be >= 0")
    elif num <= 0.0:
        raise ValueError(f"{field_name} must be > 0")
    return num


def _is_forbidden_key(key: str) -> bool:
    norm = key.strip().lower().replace("-", "_")
    return norm in _FORBIDDEN_CONFIG_KEYS or norm.endswith(_FORBIDDEN_CONFIG_SUFFIXES)


def _validate_no_secrets(obj: Any, path: str = "config") -> None:
    if isinstance(obj, dict):
        for key, val in obj.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} keys must be strings")
            child_path = f"{path}.{key}"
            if _is_forbidden_key(key):
                raise ValueError(f"Credentials or model keys are not allowed in config: {child_path}")
            _validate_no_secrets(val, child_path)
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _validate_no_secrets(item, f"{path}[{idx}]")


def _validate_batch_and_result(
    batch: dict[str, Any],
    result: dict[str, Any],
) -> tuple[str, list[tuple[str, str, str, str, str]], list[tuple[str, str, str, str, float | None, float | None, str]], str]:
    if not isinstance(batch, dict):
        raise ValueError("batch must be a dict")
    if not isinstance(result, dict):
        raise ValueError("result must be a dict")

    batch_id = _validate_non_empty_str(batch.get("batch_id"), "batch.batch_id")
    result_batch_id = _validate_non_empty_str(result.get("batch_id"), "result.batch_id")
    if batch_id != result_batch_id:
        raise SourceIntegrityError(
            f"batch_id mismatch between batch ({batch_id!r}) and result ({result_batch_id!r})"
        )

    cases = batch.get("cases")
    if not isinstance(cases, list):
        raise ValueError("batch.cases must be a list")
    results_list = result.get("results")
    if not isinstance(results_list, list):
        raise ValueError("result.results must be a list")

    cases_by_id: dict[str, tuple[str, str, str]] = {}
    case_rows: list[tuple[str, str, str, str, str]] = []
    for idx, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"batch.cases[{idx}] must be a dict")
        case_id = _validate_non_empty_str(case.get("case_id"), f"batch.cases[{idx}].case_id")
        if case_id in cases_by_id:
            raise ValueError(f"Duplicate case_id in batch.cases: {case_id!r}")
        task_id = _validate_non_empty_str(case.get("task_id"), f"batch.cases[{idx}].task_id")
        candidate_source = case.get("candidate_source")
        if not isinstance(candidate_source, str):
            raise ValueError(f"batch.cases[{idx}].candidate_source must be a string")
        expected_sha256 = hashlib.sha256(candidate_source.encode("utf-8")).hexdigest()
        cases_by_id[case_id] = (task_id, candidate_source, expected_sha256)
        case_rows.append(
            (case_id, task_id, candidate_source, expected_sha256, _canonical_json(case))
        )

    seen_result_ids: set[str] = set()
    result_rows: list[tuple[str, str, str, str, float | None, float | None, str]] = []
    for idx, res in enumerate(results_list):
        if not isinstance(res, dict):
            raise ValueError(f"result.results[{idx}] must be a dict")
        case_id = _validate_non_empty_str(res.get("case_id"), f"result.results[{idx}].case_id")
        if case_id in seen_result_ids:
            raise ValueError(f"Duplicate case_id in result.results: {case_id!r}")
        if case_id not in cases_by_id:
            raise SourceIntegrityError(
                f"Result references unknown case_id {case_id!r} not in batch {batch_id!r}"
            )
        seen_result_ids.add(case_id)

        expected_task_id, _, expected_sha256 = cases_by_id[case_id]
        res_task_id = res.get("task_id")
        if res_task_id is not None and res_task_id != expected_task_id:
            raise SourceIntegrityError(
                f"task_id mismatch for case_id {case_id!r}: {res_task_id!r} != {expected_task_id!r}"
            )

        raw_sha = res.get("source_sha256")
        if not isinstance(raw_sha, str) or raw_sha.lower() != expected_sha256:
            raise SourceIntegrityError(
                f"source_sha256 mismatch for case_id {case_id!r}: "
                f"expected {expected_sha256}, got {raw_sha!r}"
            )

        status = res.get("status")
        if not isinstance(status, str) or status not in ALLOWED_CASE_STATUSES:
            raise ValueError(
                f"Invalid status {status!r} for case_id {case_id!r}; "
                f"expected one of {sorted(ALLOWED_CASE_STATUSES)}"
            )

        median_ms = res.get("median_ms")
        if median_ms is not None:
            median_ms = _validate_finite_float(
                median_ms, f"result.results[{idx}].median_ms", allow_zero=True
            )

        elapsed_seconds = res.get("elapsed_seconds")
        if elapsed_seconds is not None:
            elapsed_seconds = _validate_finite_float(
                elapsed_seconds, f"result.results[{idx}].elapsed_seconds", allow_zero=True
            )

        result_rows.append(
            (
                case_id,
                expected_task_id,
                expected_sha256,
                status,
                median_ms,
                elapsed_seconds,
                _canonical_json(res),
            )
        )

    if len(seen_result_ids) != len(cases_by_id):
        missing = sorted(set(cases_by_id) - seen_result_ids)
        raise SourceIntegrityError(
            f"Missing result entries for batch {batch_id!r} case_ids: {missing}"
        )

    payload_sha256 = hashlib.sha256(
        _canonical_json({"batch": batch, "result": result}).encode("utf-8")
    ).hexdigest()
    return batch_id, case_rows, result_rows, payload_sha256


class Store:
    """WAL-backed SQLite store for RECURSOR runs, events, batches, and GPU budget."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._is_memory = str(self.path) == ":memory:"
        if not self._is_memory:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.path),
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._closed = False
        self._initialize()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Store is closed")

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __enter__(self) -> Store:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _initialize(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA busy_timeout = 30000")
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
            with self._transaction() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS runs (
                        run_id TEXT PRIMARY KEY,
                        config_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id TEXT NOT NULL REFERENCES runs(run_id),
                        kind TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_events_run_id_id
                    ON events(run_id, id)
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS batches (
                        batch_id TEXT PRIMARY KEY,
                        run_id TEXT NOT NULL REFERENCES runs(run_id),
                        batch_json TEXT NOT NULL,
                        result_json TEXT NOT NULL,
                        payload_sha256 TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS batch_cases (
                        batch_id TEXT NOT NULL REFERENCES batches(batch_id),
                        case_id TEXT NOT NULL,
                        task_id TEXT NOT NULL,
                        candidate_source TEXT NOT NULL,
                        source_sha256 TEXT NOT NULL,
                        case_json TEXT NOT NULL,
                        PRIMARY KEY (batch_id, case_id)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS case_results (
                        batch_id TEXT NOT NULL REFERENCES batches(batch_id),
                        case_id TEXT NOT NULL,
                        task_id TEXT NOT NULL,
                        source_sha256 TEXT NOT NULL,
                        status TEXT NOT NULL,
                        median_ms REAL,
                        elapsed_seconds REAL,
                        result_json TEXT NOT NULL,
                        PRIMARY KEY (batch_id, case_id),
                        FOREIGN KEY (batch_id, case_id) REFERENCES batch_cases(batch_id, case_id)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS gpu_reservations (
                        batch_id TEXT PRIMARY KEY,
                        run_id TEXT NOT NULL REFERENCES runs(run_id),
                        reserved_seconds REAL NOT NULL,
                        actual_seconds REAL,
                        status TEXT NOT NULL CHECK (status IN ('reserved', 'settled')),
                        reserved_at TEXT NOT NULL,
                        settled_at TEXT
                    )
                    """
                )

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._ensure_open()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _require_run(self, conn: sqlite3.Connection, run_id: str) -> None:
        row = conn.execute(
            "SELECT 1 FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown run_id: {run_id!r}")

    def create_run(self, run_id: str, config: dict[str, Any]) -> None:
        """Create a run record idempotently; rejects credentials or conflicting config."""
        run_id = _validate_non_empty_str(run_id, "run_id")
        if not isinstance(config, dict):
            raise ValueError("config must be a dict")
        _validate_no_secrets(config)
        config_json = _canonical_json(config)
        now = _utc_now_iso()

        with self._transaction() as conn:
            existing = conn.execute(
                "SELECT config_json FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if existing is not None:
                if existing["config_json"] != config_json:
                    raise ValueError(f"Conflicting config for existing run_id {run_id!r}")
                return
            conn.execute(
                "INSERT INTO runs (run_id, config_json, created_at) VALUES (?, ?, ?)",
                (run_id, config_json, now),
            )

    def event(self, run_id: str, kind: str, payload: dict[str, Any]) -> int:
        """Persist a run event atomically and return its autoincrement event ID."""
        run_id = _validate_non_empty_str(run_id, "run_id")
        kind = _validate_non_empty_str(kind, "kind")
        if not isinstance(payload, dict):
            raise ValueError("payload must be a dict")
        payload_json = _canonical_json(payload)
        now = _utc_now_iso()

        with self._transaction() as conn:
            self._require_run(conn, run_id)
            cursor = conn.execute(
                """
                INSERT INTO events (run_id, kind, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (run_id, kind, payload_json, now),
            )
            return int(cursor.lastrowid)

    def events(self, run_id: str) -> list[dict[str, Any]]:
        """Return ordered events for run_id."""
        run_id = _validate_non_empty_str(run_id, "run_id")
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                """
                SELECT id, run_id, kind, payload_json, created_at
                FROM events
                WHERE run_id = ?
                ORDER BY id ASC
                """,
                (run_id,),
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "run_id": str(row["run_id"]),
                "kind": str(row["kind"]),
                "payload": json.loads(row["payload_json"]),
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]

    def runs(self) -> list[dict[str, Any]]:
        """Return all runs in creation order."""
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                "SELECT run_id, config_json, created_at FROM runs ORDER BY rowid ASC"
            ).fetchall()
        return [
            {
                "run_id": str(row["run_id"]),
                "config": json.loads(row["config_json"]),
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]

    def record_batch(self, run_id: str, batch: dict[str, Any], result: dict[str, Any]) -> None:
        """Atomically verify source_sha256 correlation and persist batch, cases, and results."""
        run_id = _validate_non_empty_str(run_id, "run_id")
        batch_id, case_rows, result_rows, payload_sha256 = _validate_batch_and_result(
            batch, result
        )
        batch_json = _canonical_json(batch)
        result_json = _canonical_json(result)
        now = _utc_now_iso()

        with self._transaction() as conn:
            self._require_run(conn, run_id)
            existing = conn.execute(
                "SELECT run_id, payload_sha256 FROM batches WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            if existing is not None:
                if (
                    existing["run_id"] == run_id
                    and existing["payload_sha256"] == payload_sha256
                ):
                    return
                raise ValueError(f"Conflicting batch record for batch_id {batch_id!r}")

            conn.execute(
                """
                INSERT INTO batches (
                    batch_id, run_id, batch_json, result_json, payload_sha256, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (batch_id, run_id, batch_json, result_json, payload_sha256, now),
            )
            conn.executemany(
                """
                INSERT INTO batch_cases (
                    batch_id, case_id, task_id, candidate_source, source_sha256, case_json
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (batch_id, case_id, task_id, source, sha256, case_json)
                    for case_id, task_id, source, sha256, case_json in case_rows
                ],
            )
            conn.executemany(
                """
                INSERT INTO case_results (
                    batch_id, case_id, task_id, source_sha256,
                    status, median_ms, elapsed_seconds, result_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        batch_id,
                        case_id,
                        task_id,
                        sha256,
                        status,
                        median_ms,
                        elapsed_seconds,
                        res_json,
                    )
                    for (
                        case_id,
                        task_id,
                        sha256,
                        status,
                        median_ms,
                        elapsed_seconds,
                        res_json,
                    ) in result_rows
                ],
            )

    def reserve_gpu(
        self,
        run_id: str,
        batch_id: str,
        seconds: float,
        limit_seconds: float = DEFAULT_GPU_LIMIT_SECONDS,
    ) -> None:
        """Idempotently reserve GPU budget for batch_id unless it would exceed limit_seconds."""
        run_id = _validate_non_empty_str(run_id, "run_id")
        batch_id = _validate_non_empty_str(batch_id, "batch_id")
        reserve_sec = _validate_finite_float(seconds, "seconds", allow_zero=False)
        limit_sec = _validate_finite_float(limit_seconds, "limit_seconds", allow_zero=True)
        now = _utc_now_iso()

        with self._transaction() as conn:
            self._require_run(conn, run_id)
            existing = conn.execute(
                "SELECT run_id, reserved_seconds FROM gpu_reservations WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            if existing is not None:
                if (
                    existing["run_id"] == run_id
                    and math.isclose(
                        float(existing["reserved_seconds"]),
                        reserve_sec,
                        rel_tol=0.0,
                        abs_tol=_EPSILON,
                    )
                ):
                    return
                raise ValueError(f"Conflicting GPU reservation for batch_id {batch_id!r}")

            usage_row = conn.execute(
                """
                SELECT COALESCE(
                    SUM(
                        CASE
                            WHEN status = 'settled' THEN COALESCE(actual_seconds, 0.0)
                            ELSE reserved_seconds
                        END
                    ),
                    0.0
                ) AS committed
                FROM gpu_reservations
                """
            ).fetchone()
            committed = float(usage_row["committed"])
            if committed + reserve_sec > limit_sec + _EPSILON:
                raise BudgetExceededError(
                    f"GPU budget exceeded for batch_id {batch_id!r}: "
                    f"committed={committed:.3f}s + requested={reserve_sec:.3f}s > "
                    f"limit={limit_sec:.3f}s"
                )

            conn.execute(
                """
                INSERT INTO gpu_reservations (
                    batch_id, run_id, reserved_seconds, actual_seconds,
                    status, reserved_at, settled_at
                )
                VALUES (?, ?, ?, NULL, 'reserved', ?, NULL)
                """,
                (batch_id, run_id, reserve_sec, now),
            )

    def settle_gpu(self, batch_id: str, actual_seconds: float) -> None:
        """Idempotently settle a GPU reservation with confirmed elapsed seconds."""
        batch_id = _validate_non_empty_str(batch_id, "batch_id")
        actual_sec = _validate_finite_float(actual_seconds, "actual_seconds", allow_zero=True)
        now = _utc_now_iso()

        with self._transaction() as conn:
            existing = conn.execute(
                "SELECT status, actual_seconds FROM gpu_reservations WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            if existing is None:
                raise ValueError(f"Unknown batch_id for GPU settlement: {batch_id!r}")

            if existing["status"] == "settled":
                prev = float(existing["actual_seconds"])
                if math.isclose(prev, actual_sec, rel_tol=0.0, abs_tol=_EPSILON):
                    return
                raise ValueError(
                    f"Conflicting GPU settlement for batch_id {batch_id!r}: "
                    f"{prev} != {actual_sec}"
                )

            conn.execute(
                """
                UPDATE gpu_reservations
                SET actual_seconds = ?, status = 'settled', settled_at = ?
                WHERE batch_id = ?
                """,
                (actual_sec, now, batch_id),
            )

    def gpu_usage(self) -> dict[str, Any]:
        """Return aggregate and per-run GPU reservation and settlement accounting."""
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                """
                SELECT run_id, status, reserved_seconds, actual_seconds
                FROM gpu_reservations
                ORDER BY rowid ASC
                """
            ).fetchall()

        reserved_total = 0.0
        settled_total = 0.0
        pending_count = 0
        settled_count = 0
        by_run: dict[str, dict[str, float]] = {}

        for row in rows:
            run_id = str(row["run_id"])
            entry = by_run.setdefault(
                run_id,
                {"reserved_seconds": 0.0, "settled_seconds": 0.0, "committed_seconds": 0.0},
            )
            if row["status"] == "settled":
                actual = float(row["actual_seconds"] or 0.0)
                settled_total += actual
                settled_count += 1
                entry["settled_seconds"] += actual
                entry["committed_seconds"] += actual
            else:
                reserved = float(row["reserved_seconds"])
                reserved_total += reserved
                pending_count += 1
                entry["reserved_seconds"] += reserved
                entry["committed_seconds"] += reserved

        committed_total = reserved_total + settled_total
        return {
            "reserved_seconds": reserved_total,
            "settled_seconds": settled_total,
            "committed_seconds": committed_total,
            "total_seconds": committed_total,
            "pending_count": pending_count,
            "settled_count": settled_count,
            "by_run": by_run,
        }

    def batches(self, run_id: str | None = None) -> list[dict[str, Any]]:
        """Return recorded batches with parsed batch and result payloads."""
        with self._lock:
            self._ensure_open()
            if run_id is not None:
                run_id = _validate_non_empty_str(run_id, "run_id")
                rows = self._conn.execute(
                    """
                    SELECT batch_id, run_id, batch_json, result_json, payload_sha256, created_at
                    FROM batches
                    WHERE run_id = ?
                    ORDER BY rowid ASC
                    """,
                    (run_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT batch_id, run_id, batch_json, result_json, payload_sha256, created_at
                    FROM batches
                    ORDER BY rowid ASC
                    """
                ).fetchall()
        return [
            {
                "batch_id": str(row["batch_id"]),
                "run_id": str(row["run_id"]),
                "batch": json.loads(row["batch_json"]),
                "result": json.loads(row["result_json"]),
                "payload_sha256": str(row["payload_sha256"]),
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]

    def get_batch(self, batch_id: str) -> dict[str, Any] | None:
        """Return a single recorded batch record by batch_id, or None."""
        batch_id = _validate_non_empty_str(batch_id, "batch_id")
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(
                """
                SELECT batch_id, run_id, batch_json, result_json, payload_sha256, created_at
                FROM batches
                WHERE batch_id = ?
                """,
                (batch_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "batch_id": str(row["batch_id"]),
            "run_id": str(row["run_id"]),
            "batch": json.loads(row["batch_json"]),
            "result": json.loads(row["result_json"]),
            "payload_sha256": str(row["payload_sha256"]),
            "created_at": str(row["created_at"]),
        }

    def gpu_reservations(self, run_id: str | None = None) -> list[dict[str, Any]]:
        """Return GPU reservation records ordered by creation."""
        with self._lock:
            self._ensure_open()
            if run_id is not None:
                run_id = _validate_non_empty_str(run_id, "run_id")
                rows = self._conn.execute(
                    """
                    SELECT batch_id, run_id, reserved_seconds, actual_seconds,
                           status, reserved_at, settled_at
                    FROM gpu_reservations
                    WHERE run_id = ?
                    ORDER BY rowid ASC
                    """,
                    (run_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT batch_id, run_id, reserved_seconds, actual_seconds,
                           status, reserved_at, settled_at
                    FROM gpu_reservations
                    ORDER BY rowid ASC
                    """
                ).fetchall()
        return [
            {
                "batch_id": str(row["batch_id"]),
                "run_id": str(row["run_id"]),
                "reserved_seconds": float(row["reserved_seconds"]),
                "actual_seconds": float(row["actual_seconds"]) if row["actual_seconds"] is not None else None,
                "status": str(row["status"]),
                "reserved_at": str(row["reserved_at"]),
                "settled_at": str(row["settled_at"]) if row["settled_at"] is not None else None,
            }
            for row in rows
        ]
