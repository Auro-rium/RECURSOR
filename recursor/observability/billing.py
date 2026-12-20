"""Read-only Backboard billing usage client and conservative local reconciliation."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
import re
from typing import Any, Sequence
import urllib.error
import urllib.parse
import urllib.request

from recursor.inference import BackboardError

__all__ = [
    "BACKBOARD_BILLING_USAGE_URL",
    "DEFAULT_MAX_SECONDS",
    "DEFAULT_PAGE_SIZE",
    "DEFAULT_TIMEOUT_SECONDS",
    "BackboardError",
    "fetch_usage",
    "reconcile",
    "redact_secrets",
]

BACKBOARD_BILLING_USAGE_URL = "https://app.backboard.io/api/billing/usage/recent"
DEFAULT_PAGE_SIZE = 100
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_SECONDS = 300.0

_SECRET_ENV_SUBSTRINGS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL")
_HEADER_SECRET_RE = re.compile(
    r"(?i)\b(x-api-key|authorization|bearer)\s*([:=]|\s+)\s*([^\s,;\"']+)"
)

_FORBIDDEN_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "x_api_key",
        "model_key",
        "secret",
        "secret_key",
        "access_key",
        "private_key",
        "auth_token",
        "access_token",
        "refresh_token",
        "bearer_token",
        "authorization",
        "password",
        "passwd",
        "credentials",
        "credential",
        "kaggle_key",
        "backboard_key",
        "backboard_api_key",
    }
)

_FORBIDDEN_SUFFIXES: tuple[str, ...] = (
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

_SAFE_INT_FIELDS: tuple[str, ...] = (
    "input_tokens",
    "output_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "vector_reads",
)

_SAFE_FLOAT_FIELDS: tuple[str, ...] = (
    "vector_cost_usd",
    "memory_write_cost_usd",
    "amount_deducted_usd",
)

_SAFE_STR_FIELDS: tuple[str, ...] = (
    "date",
    "model",
    "credit_type",
)


def _is_forbidden_key(key: str) -> bool:
    norm = key.strip().lower().replace("-", "_")
    return norm in _FORBIDDEN_KEYS or norm.endswith(_FORBIDDEN_SUFFIXES)


def redact_secrets(text: str | None, *secrets: str) -> str:
    """Redact explicit secrets, secret-named env vars, and auth headers from text."""
    if not text:
        return ""
    redacted = str(text)
    candidates: list[str] = []
    for secret in secrets:
        if isinstance(secret, str) and secret:
            candidates.append(secret)
            stripped = secret.strip()
            if stripped:
                candidates.append(stripped)
    for key, val in os.environ.items():
        if not val or len(val) < 4:
            continue
        upper = key.upper()
        if any(marker in upper for marker in _SECRET_ENV_SUBSTRINGS):
            candidates.append(val)
    for candidate in sorted(set(candidates), key=len, reverse=True):
        redacted = redacted.replace(candidate, "[REDACTED]")
    redacted = _HEADER_SECRET_RE.sub(
        lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]",
        redacted,
    )
    return redacted


def _sanitize_billing_item(item: dict[str, Any], *secrets: str) -> dict[str, Any]:
    """Copy a billing payload dict while stripping secret keys and redacting strings."""
    cleaned: dict[str, Any] = {}
    for key, value in item.items():
        if not isinstance(key, str) or _is_forbidden_key(key):
            continue
        if isinstance(value, str):
            cleaned[key] = redact_secrets(value, *secrets)
        else:
            cleaned[key] = value
    return cleaned


def _read_error_body(exc: urllib.error.HTTPError, *secrets: str) -> str:
    try:
        raw = exc.read()
    except Exception:
        return ""
    if not raw:
        return ""
    text = (
        raw.decode("utf-8", errors="replace").strip()
        if isinstance(raw, (bytes, bytearray))
        else str(raw).strip()
    )
    text = redact_secrets(text, *secrets)
    if len(text) > 500:
        return text[:500] + "..."
    return text


def _build_usage_url(
    endpoint: str,
    *,
    page: int,
    page_size: int,
    start: str | None,
    end: str | None,
    model: str | None,
) -> str:
    parts = urllib.parse.urlsplit(endpoint)
    query_items = [
        (k, v)
        for k, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=False)
        if k not in {"page", "page_size", "start", "end", "model"}
    ]
    query_items.append(("page", str(page)))
    query_items.append(("page_size", str(page_size)))
    if start:
        query_items.append(("start", start))
    if end:
        query_items.append(("end", end))
    if model:
        query_items.append(("model", model))
    encoded = urllib.parse.urlencode(query_items)
    return urllib.parse.urlunsplit(
        (parts.scheme, parts.netloc, parts.path, encoded, parts.fragment)
    )


def _validate_optional_filter(value: str | None, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    stripped = value.strip()
    return stripped if stripped else None


def fetch_usage(
    api_key: str,
    start: str,
    end: str,
    model: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    page_size: int = DEFAULT_PAGE_SIZE,
    endpoint: str = BACKBOARD_BILLING_USAGE_URL,
) -> list[dict[str, Any]]:
    """Fetch all paginated Backboard billing usage events via read-only GET."""
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("api_key must be a non-empty string")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError("timeout must be a positive number")
    timeout_float = float(timeout)
    if not math.isfinite(timeout_float) or timeout_float <= 0.0:
        raise ValueError("timeout must be a positive finite number")
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size <= 0:
        raise ValueError("page_size must be a positive integer")
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ValueError("endpoint must be a non-empty string")

    start_filter = _validate_optional_filter(start, "start")
    end_filter = _validate_optional_filter(end, "end")
    model_filter = _validate_optional_filter(model, "model")
    clean_endpoint = endpoint.strip()

    all_rows: list[dict[str, Any]] = []
    page = 1

    while True:
        url = _build_usage_url(
            clean_endpoint,
            page=page,
            page_size=page_size,
            start=start_filter,
            end=end_filter,
            model=model_filter,
        )
        request = urllib.request.Request(
            url=url,
            headers={
                "X-API-Key": api_key,
                "Accept": "application/json",
            },
            method="GET",
        )

        try:
            with urllib.request.urlopen(request, timeout=timeout_float) as response:
                raw_bytes = response.read()
        except urllib.error.HTTPError as exc:
            detail = _read_error_body(exc, api_key)
            raise BackboardError(
                f"Backboard billing API returned HTTP {exc.code}"
                + (f": {detail}" if detail else "")
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            detail = redact_secrets(str(exc), api_key)
            raise BackboardError(
                f"Backboard billing API request failed: {detail}"
            ) from exc

        try:
            raw_text = (
                raw_bytes.decode("utf-8")
                if isinstance(raw_bytes, (bytes, bytearray))
                else str(raw_bytes)
            )
            payload = json.loads(raw_text)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            detail = redact_secrets(str(exc), api_key)
            raise BackboardError(
                f"Invalid JSON response from Backboard billing API: {detail}"
            ) from exc

        if not isinstance(payload, dict):
            raise BackboardError(
                f"Expected JSON object from Backboard billing API, got {type(payload).__name__}"
            )

        data = payload.get("data")
        if not isinstance(data, list):
            raise BackboardError("Backboard billing response missing 'data' list")

        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                raise BackboardError(
                    f"Backboard billing response data[{idx}] must be an object"
                )
            all_rows.append(_sanitize_billing_item(item, api_key))

        pagination = payload.get("pagination")
        if pagination is None:
            if len(data) < page_size:
                break
            page += 1
            continue

        if not isinstance(pagination, dict):
            raise BackboardError("Backboard billing response 'pagination' must be an object")

        resp_page = pagination.get("page")
        if resp_page is not None:
            if isinstance(resp_page, bool) or not isinstance(resp_page, int) or resp_page != page:
                raise BackboardError(
                    f"Unexpected billing pagination page {resp_page!r}; expected {page}"
                )

        total_pages = pagination.get("total_pages")
        if total_pages is not None:
            if isinstance(total_pages, bool) or not isinstance(total_pages, int) or total_pages < 0:
                raise BackboardError(
                    f"Invalid billing pagination total_pages: {total_pages!r}"
                )
            if total_pages == 0 or page >= total_pages:
                break
        else:
            total = pagination.get("total")
            if (
                total is not None
                and not isinstance(total, bool)
                and isinstance(total, int)
                and total >= 0
                and len(all_rows) >= total
            ):
                break
            if not data or len(data) < page_size:
                break

        page += 1

    return all_rows


def _parse_utc_datetime(value: Any) -> datetime | None:
    """Parse an ISO-8601 string, datetime, or epoch seconds into a UTC datetime."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return (
            value.replace(tzinfo=timezone.utc)
            if value.tzinfo is None
            else value.astimezone(timezone.utc)
        )
    if isinstance(value, (int, float)):
        num = float(value)
        if not math.isfinite(num):
            return None
        try:
            return datetime.fromtimestamp(num, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith(("z", "Z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
        return (
            parsed.replace(tzinfo=timezone.utc)
            if parsed.tzinfo is None
            else parsed.astimezone(timezone.utc)
        )
    return None


def _non_bool_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    if not math.isfinite(num):
        return None
    return num


def _non_empty_str(value: Any) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return None


def _extract_local_match_key(
    row: dict[str, Any],
) -> tuple[str, tuple[str, int, int], datetime] | None:
    if not isinstance(row, dict):
        return None
    request_id = _non_empty_str(row.get("request_id"))
    model = _non_empty_str(row.get("model"))
    usage = row.get("usage") if isinstance(row.get("usage"), dict) else {}

    raw_in = row["input_tokens"] if "input_tokens" in row else usage.get("input_tokens")
    raw_out = row["output_tokens"] if "output_tokens" in row else usage.get("output_tokens")
    input_tokens = _non_bool_int(raw_in)
    output_tokens = _non_bool_int(raw_out)

    ts_raw = row.get("finished_at")
    if ts_raw is None or (isinstance(ts_raw, str) and not ts_raw.strip()):
        ts_raw = row.get("time")
    ts_utc = _parse_utc_datetime(ts_raw)

    if (
        request_id is None
        or model is None
        or input_tokens is None
        or output_tokens is None
        or ts_utc is None
    ):
        return None
    return request_id, (model, input_tokens, output_tokens), ts_utc


def _extract_billing_match_key(
    row: dict[str, Any],
) -> tuple[tuple[str, int, int], datetime] | None:
    if not isinstance(row, dict):
        return None
    model = _non_empty_str(row.get("model"))
    input_tokens = _non_bool_int(row.get("input_tokens"))
    output_tokens = _non_bool_int(row.get("output_tokens"))
    ts_utc = _parse_utc_datetime(row.get("date"))
    if model is None or input_tokens is None or output_tokens is None or ts_utc is None:
        return None
    return (model, input_tokens, output_tokens), ts_utc


def _build_safe_billing_metadata(
    billing_row: dict[str, Any],
    time_delta_seconds: float,
) -> dict[str, Any]:
    """Extract only safe billing fields, strictly preserving zero values."""
    meta: dict[str, Any] = {}
    for field in _SAFE_STR_FIELDS:
        if field in billing_row and billing_row[field] is not None:
            val = _non_empty_str(billing_row[field])
            if val is not None:
                meta[field] = redact_secrets(val)
    for field in _SAFE_INT_FIELDS:
        if field in billing_row and billing_row[field] is not None:
            val = _non_bool_int(billing_row[field])
            if val is not None:
                meta[field] = val
    for field in _SAFE_FLOAT_FIELDS:
        if field in billing_row and billing_row[field] is not None:
            val = _finite_number(billing_row[field])
            if val is not None:
                meta[field] = val
    meta["time_delta_seconds"] = round(time_delta_seconds, 6)
    return meta


def reconcile(
    rows: list[dict[str, Any]],
    billing_rows: list[dict[str, Any]],
    *,
    max_seconds: float = DEFAULT_MAX_SECONDS,
) -> dict[str, dict[str, Any]]:
    """Map local request_id to safe billing metadata on unique reciprocal matches.

    A local row and a billing row are compatible only when ``model``, exact
    ``input_tokens``, exact ``output_tokens``, and UTC timestamps (local
    ``finished_at``/``time`` vs billing ``date``) are within ``max_seconds``.
    Only 1-to-1 reciprocal matches are returned; any ambiguity or duplicate
    remains absent from the returned dict.
    """
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
        raise ValueError("rows must be a list of request dicts")
    if not isinstance(billing_rows, Sequence) or isinstance(billing_rows, (str, bytes, bytearray)):
        raise ValueError("billing_rows must be a list of billing dicts")
    if isinstance(max_seconds, bool) or not isinstance(max_seconds, (int, float)):
        raise ValueError("max_seconds must be a finite non-negative number")
    max_delta = float(max_seconds)
    if not math.isfinite(max_delta) or max_delta < 0.0:
        raise ValueError("max_seconds must be a finite non-negative number")

    request_id_counts: Counter[str] = Counter()
    for row in rows:
        if isinstance(row, dict):
            rid = _non_empty_str(row.get("request_id"))
            if rid is not None:
                request_id_counts[rid] += 1

    local_entries: list[tuple[str, tuple[str, int, int], datetime]] = []
    local_by_signature: dict[tuple[str, int, int], list[int]] = {}
    for row in rows:
        extracted = _extract_local_match_key(row)
        if extracted is None:
            continue
        rid, sig, ts_utc = extracted
        idx = len(local_entries)
        local_entries.append((rid, sig, ts_utc))
        local_by_signature.setdefault(sig, []).append(idx)

    billing_entries: list[tuple[dict[str, Any], tuple[str, int, int], datetime]] = []
    billing_by_signature: dict[tuple[str, int, int], list[int]] = {}
    for b_row in billing_rows:
        extracted_b = _extract_billing_match_key(b_row)
        if extracted_b is None:
            continue
        sig, ts_utc = extracted_b
        b_idx = len(billing_entries)
        billing_entries.append((b_row, sig, ts_utc))
        billing_by_signature.setdefault(sig, []).append(b_idx)

    local_candidates: dict[int, list[tuple[int, float]]] = {}
    billing_candidates: dict[int, list[int]] = {}

    for sig, l_indices in local_by_signature.items():
        b_indices = billing_by_signature.get(sig)
        if not b_indices:
            continue
        for l_idx in l_indices:
            _, _, l_ts = local_entries[l_idx]
            for b_idx in b_indices:
                _, _, b_ts = billing_entries[b_idx]
                delta = abs((l_ts - b_ts).total_seconds())
                if delta <= max_delta:
                    local_candidates.setdefault(l_idx, []).append((b_idx, delta))
                    billing_candidates.setdefault(b_idx, []).append(l_idx)

    matched: dict[str, dict[str, Any]] = {}
    for l_idx, b_matches in local_candidates.items():
        if len(b_matches) != 1:
            continue
        b_idx, delta = b_matches[0]
        if len(billing_candidates.get(b_idx, ())) != 1:
            continue
        rid, _, _ = local_entries[l_idx]
        # Duplicate request_ids are ambiguous and excluded from matching.
        if request_id_counts[rid] != 1:
            continue
        b_row, _, _ = billing_entries[b_idx]
        matched[rid] = _build_safe_billing_metadata(b_row, delta)

    return matched
