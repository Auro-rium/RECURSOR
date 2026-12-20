"""Generation reflection: propose validated, transferable skills from dev-task outcomes."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Sequence
import urllib.error
import urllib.request

from recursor.evolution.prompts import compose_reflection_prompt, sha256_text
from recursor.evolution.skills import VALID_STRATEGIES, make_skill_id
from recursor.inference import (
    BACKBOARD_MESSAGES_URL,
    BackboardError,
    _extract_usage,
    _optional_nonempty_str,
    _read_error_body,
)
from recursor.observability.ledger import inference_context

MAX_PROPOSALS_PER_GEN: int = 2
VALID_MUTATION_TYPES: tuple[str, ...] = ("new", "refine", "instruction")
VALID_FAMILIES: tuple[str, ...] = (
    "memory_layout",
    "reductions",
    "tiled_numerics",
    "stencils",
    "general",
)

_DEFAULT_STRATEGIES: tuple[str, ...] = ("memory", "parallel")

_FENCE_RE = re.compile(r"```(?P<lang>[^\n`]*)\n(?P<body>.*?)```", re.DOTALL)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-+/=]{16,}\b", re.IGNORECASE),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(
        r"(?i)\b(?:x-api-key|api[_-]?key|backboard[_-]?api[_-]?key|kaggle[_-]?key|"
        r"auth[_-]?token|access[_-]?token|refresh[_-]?token|secret[_-]?key|password)"
        r"\s*[:=]\s*['\"]?[^\s'\",;]{8,}"
    ),
)


@dataclass(frozen=True)
class SkillProposal:
    """Validated candidate skill mutation proposed by generation reflection."""

    proposal_id: str
    title: str
    summary: str
    body: str
    family: str
    tags: tuple[str, ...]
    origin_task_id: str
    origin_case_id: str | None
    target_transfer_task_id: str | None
    recommended_strategies: tuple[str, ...]
    failure_conditions: tuple[str, ...]
    evidence_claims: tuple[str, ...]
    hypotheses: tuple[str, ...]
    mutation_type: str
    parent_id: str | None
    origin_generation: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "title": self.title,
            "summary": self.summary,
            "body": self.body,
            "family": self.family,
            "tags": list(self.tags),
            "origin_task_id": self.origin_task_id,
            "origin_case_id": self.origin_case_id,
            "target_transfer_task_id": self.target_transfer_task_id,
            "recommended_strategies": list(self.recommended_strategies),
            "failure_conditions": list(self.failure_conditions),
            "evidence_claims": list(self.evidence_claims),
            "hypotheses": list(self.hypotheses),
            "mutation_type": self.mutation_type,
            "parent_id": self.parent_id,
            "origin_generation": self.origin_generation,
        }


@dataclass(frozen=True)
class ReflectionOutcome:
    """Durable reflection checkpoint payload (never stores raw prompts or secrets)."""

    generation: int
    status: str
    prompt_sha256: str
    provider: str | None
    model: str | None
    message_id: str | None
    thread_id: str | None
    usage: dict[str, Any]
    elapsed_seconds: float
    observations: tuple[str, ...]
    hypotheses: tuple[str, ...]
    proposals: tuple[SkillProposal, ...]
    rejected_proposals: tuple[dict[str, Any], ...]
    error_type: str | None
    error: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "status": self.status,
            "prompt_sha256": self.prompt_sha256,
            "provider": self.provider,
            "model": self.model,
            "message_id": self.message_id,
            "thread_id": self.thread_id,
            "usage": dict(self.usage),
            "elapsed_seconds": self.elapsed_seconds,
            "observations": list(self.observations),
            "hypotheses": list(self.hypotheses),
            "proposals": [p.to_dict() for p in self.proposals],
            "rejected_proposals": [dict(r) for r in self.rejected_proposals],
            "error_type": self.error_type,
            "error": self.error,
        }


def _contains_secret(text: str) -> bool:
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def _redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    redacted = text
    for secret in extra_secrets:
        if isinstance(secret, str) and secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def _clean_str_tuple(value: Any, *, drop_secrets: bool = True) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        items: list[Any] = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return ()
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if not text:
            continue
        if drop_secrets and _contains_secret(text):
            continue
        if text not in seen:
            seen.add(text)
            cleaned.append(text)
    return tuple(cleaned)


def _iter_balanced_json_objects(text: str):
    """Yield candidate outermost `{...}` substrings respecting JSON string escaping."""
    n = len(text)
    idx = 0
    while idx < n:
        start = text.find("{", idx)
        if start == -1:
            return
        depth = 0
        in_string = False
        escaped = False
        end = -1
        for pos in range(start, n):
            ch = text[pos]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = pos + 1
                    break
        if end != -1:
            yield text[start:end]
            idx = end
        else:
            return


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from raw JSON, fenced JSON, or outermost balanced braces."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Reflection response text must be a non-empty string")

    stripped = text.strip()

    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    json_fences: list[str] = []
    other_fences: list[str] = []
    for match in _FENCE_RE.finditer(stripped):
        lang = match.group("lang").strip().lower().split()[0] if match.group("lang").strip() else ""
        body = match.group("body").strip()
        if not body:
            continue
        if lang == "json":
            json_fences.append(body)
        else:
            other_fences.append(body)

    for body in (*json_fences, *other_fences):
        try:
            parsed = json.loads(body)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    for candidate in _iter_balanced_json_objects(stripped):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    raise ValueError("Could not extract a valid JSON object from reflection response")


def _make_proposal_id(title: str, generation: int) -> str:
    return make_skill_id(title, generation)


def _proposal_has_secret(raw: dict[str, Any]) -> bool:
    for key in (
        "title",
        "summary",
        "body",
        "origin_task_id",
        "origin_case_id",
        "target_transfer_task_id",
        "parent_id",
        "family",
        "mutation_type",
    ):
        val = raw.get(key)
        if isinstance(val, str) and _contains_secret(val):
            return True
    for key in ("tags", "failure_conditions", "evidence_claims", "hypotheses", "recommended_strategies"):
        val = raw.get(key)
        if isinstance(val, (list, tuple)):
            for item in val:
                if isinstance(item, str) and _contains_secret(item):
                    return True
        elif isinstance(val, str) and _contains_secret(val):
            return True
    return False


def _rejected_entry(raw: Any, reason: str) -> dict[str, Any]:
    title = None
    origin_task_id = None
    if isinstance(raw, dict):
        if isinstance(raw.get("title"), str) and raw["title"].strip():
            title = _redact_secrets(raw["title"].strip())
        if isinstance(raw.get("origin_task_id"), str) and raw["origin_task_id"].strip():
            origin_task_id = _redact_secrets(raw["origin_task_id"].strip())
    entry: dict[str, Any] = {"reason": reason}
    if title is not None:
        entry["title"] = title
    if origin_task_id is not None:
        entry["origin_task_id"] = origin_task_id
    return entry


def parse_reflection_response(
    text: str,
    *,
    generation: int,
    valid_dev_task_ids: set[str] | Sequence[str],
    max_proposals: int = MAX_PROPOSALS_PER_GEN,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[SkillProposal, ...],
    tuple[dict[str, Any], ...],
]:
    """Parse and validate a reflection JSON response into observations, hypotheses, and proposals."""
    data = _extract_json_object(text)

    observations = _clean_str_tuple(data.get("observations"), drop_secrets=True)
    hypotheses = _clean_str_tuple(data.get("hypotheses"), drop_secrets=True)

    raw_proposals = data.get("proposals", [])
    if raw_proposals is None:
        raw_proposals = []
    if not isinstance(raw_proposals, list):
        raise ValueError("Reflection JSON field 'proposals' must be a list")

    valid_tasks = {str(t).strip() for t in valid_dev_task_ids if str(t).strip()}
    cap = max(0, int(max_proposals))

    accepted: list[SkillProposal] = []
    rejected: list[dict[str, Any]] = []
    seen_titles: set[str] = set()

    for raw in raw_proposals:
        if not isinstance(raw, dict):
            rejected.append(_rejected_entry(raw, "invalid_proposal_type"))
            continue

        if _proposal_has_secret(raw):
            rejected.append(_rejected_entry(raw, "forbidden_secret_pattern"))
            continue

        title = _optional_nonempty_str(raw.get("title"))
        if not title:
            rejected.append(_rejected_entry(raw, "missing_required_field:title"))
            continue

        summary = _optional_nonempty_str(raw.get("summary"))
        if not summary:
            rejected.append(_rejected_entry(raw, "missing_required_field:summary"))
            continue

        body = _optional_nonempty_str(raw.get("body"))
        if not body:
            rejected.append(_rejected_entry(raw, "missing_required_field:body"))
            continue

        origin_task_id = _optional_nonempty_str(raw.get("origin_task_id"))
        if not origin_task_id or origin_task_id not in valid_tasks:
            rejected.append(_rejected_entry(raw, "invalid_origin_task_id"))
            continue

        target_transfer_task_id = _optional_nonempty_str(raw.get("target_transfer_task_id"))
        if target_transfer_task_id is not None:
            if target_transfer_task_id not in valid_tasks:
                rejected.append(_rejected_entry(raw, "invalid_target_transfer_task_id"))
                continue
            if target_transfer_task_id == origin_task_id:
                rejected.append(_rejected_entry(raw, "target_transfer_equals_origin"))
                continue

        raw_mutation = _optional_nonempty_str(raw.get("mutation_type"))
        mutation_type = raw_mutation.lower() if raw_mutation else "new"
        if mutation_type not in VALID_MUTATION_TYPES:
            rejected.append(_rejected_entry(raw, "invalid_mutation_type"))
            continue

        raw_strategies = raw.get("recommended_strategies")
        if raw_strategies is None or (isinstance(raw_strategies, (list, tuple)) and len(raw_strategies) == 0):
            recommended_strategies = _DEFAULT_STRATEGIES
        elif isinstance(raw_strategies, (list, tuple)):
            parsed_strategies: list[str] = []
            invalid_strategy = False
            for item in raw_strategies:
                if not isinstance(item, str) or not item.strip():
                    invalid_strategy = True
                    break
                norm = item.strip().lower()
                if norm not in VALID_STRATEGIES:
                    invalid_strategy = True
                    break
                if norm not in parsed_strategies:
                    parsed_strategies.append(norm)
            if invalid_strategy or not parsed_strategies:
                rejected.append(_rejected_entry(raw, "invalid_recommended_strategies"))
                continue
            recommended_strategies = tuple(parsed_strategies)
        else:
            rejected.append(_rejected_entry(raw, "invalid_recommended_strategies"))
            continue

        title_key = title.casefold()
        if title_key in seen_titles:
            rejected.append(_rejected_entry(raw, "duplicate_title"))
            continue

        if len(accepted) >= cap:
            rejected.append(_rejected_entry(raw, "exceeds_max_proposals_per_gen"))
            continue

        raw_family = _optional_nonempty_str(raw.get("family"))
        family = raw_family.lower() if raw_family and raw_family.lower() in VALID_FAMILIES else "general"

        proposal_id = _optional_nonempty_str(raw.get("proposal_id")) or _make_proposal_id(title, generation)

        accepted.append(
            SkillProposal(
                proposal_id=proposal_id,
                title=title,
                summary=summary,
                body=body,
                family=family,
                tags=_clean_str_tuple(raw.get("tags"), drop_secrets=True),
                origin_task_id=origin_task_id,
                origin_case_id=_optional_nonempty_str(raw.get("origin_case_id")),
                target_transfer_task_id=target_transfer_task_id,
                recommended_strategies=recommended_strategies,
                failure_conditions=_clean_str_tuple(raw.get("failure_conditions"), drop_secrets=True),
                evidence_claims=_clean_str_tuple(raw.get("evidence_claims"), drop_secrets=True),
                hypotheses=_clean_str_tuple(raw.get("hypotheses"), drop_secrets=True),
                mutation_type=mutation_type,
                parent_id=_optional_nonempty_str(raw.get("parent_id")),
                origin_generation=generation,
            )
        )
        seen_titles.add(title_key)

    return observations, hypotheses, tuple(accepted), tuple(rejected)


def _normalize_client_result(
    raw_result: Any,
    *,
    default_provider: str | None,
    default_model: str | None,
    elapsed_seconds: float,
) -> dict[str, Any]:
    if isinstance(raw_result, str):
        return {
            "text": raw_result,
            "provider": default_provider,
            "model": default_model,
            "message_id": None,
            "thread_id": None,
            "usage": {},
            "elapsed_seconds": elapsed_seconds,
        }
    if not isinstance(raw_result, dict):
        raise ValueError(f"Unsupported reflection client response type: {type(raw_result).__name__}")

    if "text" in raw_result and isinstance(raw_result["text"], str):
        text = raw_result["text"]
    elif "content" in raw_result and isinstance(raw_result["content"], str):
        text = raw_result["content"]
    elif "source" in raw_result and isinstance(raw_result["source"], str):
        text = raw_result["source"]
    else:
        text = json.dumps(raw_result)

    return {
        "text": text,
        "provider": _optional_nonempty_str(raw_result.get("provider")) or default_provider,
        "model": _optional_nonempty_str(raw_result.get("model")) or default_model,
        "message_id": _optional_nonempty_str(raw_result.get("message_id")),
        "thread_id": _optional_nonempty_str(raw_result.get("thread_id")),
        "usage": _extract_usage(raw_result),
        "elapsed_seconds": float(raw_result.get("elapsed_seconds", elapsed_seconds)),
    }


def _call_reflection_model(client: Any, prompt: str) -> dict[str, Any]:
    """Call a reflection model expecting JSON/text without CUDA code-fence enforcement."""
    default_provider = _optional_nonempty_str(getattr(client, "provider", None))
    default_model = _optional_nonempty_str(getattr(client, "model", None))

    if callable(getattr(client, "generate_text", None)):
        start = time.monotonic()
        raw = client.generate_text(prompt)
        elapsed = max(0.0, time.monotonic() - start)
        return _normalize_client_result(
            raw,
            default_provider=default_provider,
            default_model=default_model,
            elapsed_seconds=elapsed,
        )

    if callable(getattr(client, "generate_json", None)):
        start = time.monotonic()
        raw = client.generate_json(prompt)
        elapsed = max(0.0, time.monotonic() - start)
        return _normalize_client_result(
            raw,
            default_provider=default_provider,
            default_model=default_model,
            elapsed_seconds=elapsed,
        )

    api_key = getattr(client, "_api_key", None)
    if (
        isinstance(api_key, str)
        and api_key.strip()
        and default_provider
        and default_model
    ):
        endpoint = (
            _optional_nonempty_str(getattr(client, "endpoint", None))
            or _optional_nonempty_str(getattr(client, "_endpoint", None))
            or BACKBOARD_MESSAGES_URL
        )
        timeout = float(getattr(client, "timeout", 120.0))
        telemetry = getattr(client, "telemetry", None)

        observation: dict[str, Any] = {}
        started = time.monotonic()
        request_id = telemetry.start(default_provider, default_model, prompt) if telemetry else None
        try:
            payload = {
                "content": prompt,
                "llm_provider": default_provider,
                "model_name": default_model,
                "memory": "off",
                "web_search": "off",
                "stream": False,
            }
            request_body = json.dumps(payload).encode("utf-8")
            request = urllib.request.Request(
                url=endpoint,
                data=request_body,
                headers={
                    "X-API-Key": api_key,
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                method="POST",
            )

            http_start = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    raw_bytes = response.read()
            except urllib.error.HTTPError as exc:
                detail = _read_error_body(exc, api_key)
                raise BackboardError(
                    f"Backboard API returned HTTP {exc.code}"
                    + (f": {detail}" if detail else "")
                ) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                detail = str(exc).replace(api_key, "[REDACTED]")
                raise BackboardError(f"Backboard API request failed: {detail}") from exc

            elapsed_seconds = max(0.0, time.monotonic() - http_start)

            try:
                raw_text = (
                    raw_bytes.decode("utf-8")
                    if isinstance(raw_bytes, (bytes, bytearray))
                    else str(raw_bytes)
                )
                data = json.loads(raw_text)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise BackboardError(f"Invalid JSON response from Backboard API: {exc}") from exc

            if not isinstance(data, dict):
                raise BackboardError(
                    f"Expected JSON object from Backboard API, got {type(data).__name__}"
                )

            observation.update(
                {
                    "provider": (
                        _optional_nonempty_str(data.get("model_provider"))
                        or _optional_nonempty_str(data.get("provider"))
                        or default_provider
                    ),
                    "model": (
                        _optional_nonempty_str(data.get("model_name"))
                        or _optional_nonempty_str(data.get("model"))
                        or default_model
                    ),
                    "message_id": _optional_nonempty_str(data.get("message_id")),
                    "thread_id": _optional_nonempty_str(data.get("thread_id")),
                    "usage": _extract_usage(data),
                }
            )

            status = data.get("status")
            if not isinstance(status, str) or status.strip().upper() != "COMPLETED":
                error_detail = data.get("error") or data.get("detail") or data.get("message")
                msg = f"Backboard response did not complete (status={status!r})"
                if error_detail:
                    msg += f": {str(error_detail).replace(api_key, '[REDACTED]')}"
                raise BackboardError(msg)

            if data.get("error"):
                error_text = str(data["error"]).replace(api_key, "[REDACTED]")
                raise BackboardError(f"Backboard response reported error: {error_text}")

            content = data.get("content")
            if not isinstance(content, str) or not content.strip():
                raise BackboardError("Backboard response missing non-empty content")

            result = {
                "text": content,
                **observation,
                "elapsed_seconds": elapsed_seconds,
            }
        except BaseException as exc:
            if request_id:
                telemetry.finish(
                    request_id,
                    "error",
                    observation,
                    elapsed_seconds=time.monotonic() - started,
                    error_type=type(exc).__name__,
                )
            raise

        if request_id:
            telemetry.finish(
                request_id,
                "completed",
                result,
                elapsed_seconds=time.monotonic() - started,
            )
        return result

    if callable(getattr(client, "generate", None)):
        start = time.monotonic()
        raw = client.generate(prompt)
        elapsed = max(0.0, time.monotonic() - start)
        return _normalize_client_result(
            raw,
            default_provider=default_provider,
            default_model=default_model,
            elapsed_seconds=elapsed,
        )

    raise TypeError(
        "Unsupported reflection client: expected generate_text, generate_json, "
        "BackboardClient credentials, or generate"
    )


def _extract_existing_skills(registry: Any) -> Sequence[Any]:
    if registry is None:
        return ()
    if hasattr(registry, "active_skills") and callable(registry.active_skills):
        return registry.active_skills()
    if hasattr(registry, "all") and callable(registry.all):
        return registry.all()
    if hasattr(registry, "list_skills") and callable(registry.list_skills):
        return registry.list_skills()
    if isinstance(registry, (list, tuple)):
        return registry
    return ()


def _compose_prompt(
    generation: int,
    task_summaries: Sequence[dict[str, Any]],
    registry: Any,
    max_proposals: int,
    valid_dev_task_ids: Sequence[str],
) -> tuple[str, str]:
    composed = compose_reflection_prompt(
        generation,
        task_summaries,
        existing_skills=_extract_existing_skills(registry),
        max_proposals=max_proposals,
        valid_dev_task_ids=valid_dev_task_ids,
    )
    prompt_text = str(composed["prompt"])
    prompt_sha256 = str(composed.get("prompt_sha256") or sha256_text(prompt_text))
    return prompt_text, prompt_sha256


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _proposal_from_dict(data: dict[str, Any]) -> SkillProposal:
    return SkillProposal(
        proposal_id=str(data["proposal_id"]),
        title=str(data["title"]),
        summary=str(data["summary"]),
        body=str(data["body"]),
        family=str(data.get("family", "general")),
        tags=tuple(str(x) for x in data.get("tags", ())),
        origin_task_id=str(data["origin_task_id"]),
        origin_case_id=_optional_nonempty_str(data.get("origin_case_id")),
        target_transfer_task_id=_optional_nonempty_str(data.get("target_transfer_task_id")),
        recommended_strategies=tuple(str(x) for x in data.get("recommended_strategies", ())),
        failure_conditions=tuple(str(x) for x in data.get("failure_conditions", ())),
        evidence_claims=tuple(str(x) for x in data.get("evidence_claims", ())),
        hypotheses=tuple(str(x) for x in data.get("hypotheses", ())),
        mutation_type=str(data.get("mutation_type", "new")),
        parent_id=_optional_nonempty_str(data.get("parent_id")),
        origin_generation=int(data["origin_generation"]),
    )


def _outcome_from_dict(data: dict[str, Any]) -> ReflectionOutcome:
    return ReflectionOutcome(
        generation=int(data["generation"]),
        status=str(data["status"]),
        prompt_sha256=str(data["prompt_sha256"]),
        provider=_optional_nonempty_str(data.get("provider")),
        model=_optional_nonempty_str(data.get("model")),
        message_id=_optional_nonempty_str(data.get("message_id")),
        thread_id=_optional_nonempty_str(data.get("thread_id")),
        usage=dict(data["usage"]) if isinstance(data.get("usage"), dict) else {},
        elapsed_seconds=float(data.get("elapsed_seconds", 0.0)),
        observations=tuple(str(x) for x in data.get("observations", ())),
        hypotheses=tuple(str(x) for x in data.get("hypotheses", ())),
        proposals=tuple(
            _proposal_from_dict(p)
            for p in data.get("proposals", ())
            if isinstance(p, dict)
        ),
        rejected_proposals=tuple(
            dict(r)
            for r in data.get("rejected_proposals", ())
            if isinstance(r, dict)
        ),
        error_type=_optional_nonempty_str(data.get("error_type")),
        error=_optional_nonempty_str(data.get("error")),
    )


def reflect_on_generation(
    client: Any,
    generation: int,
    task_summaries: Sequence[dict[str, Any]],
    *,
    registry: Any,
    run_id: str,
    run_dir: Path,
    valid_dev_task_ids: Sequence[str],
    max_proposals: int = MAX_PROPOSALS_PER_GEN,
    reuse_checkpoint: bool = True,
) -> ReflectionOutcome:
    """Reflect on a completed generation and atomically persist the outcome checkpoint."""
    checkpoint_path = Path(run_dir) / f"gen-{generation}" / "reflection.json"
    prompt, prompt_sha256 = _compose_prompt(
        generation,
        task_summaries,
        registry,
        max_proposals,
        valid_dev_task_ids,
    )

    if reuse_checkpoint and checkpoint_path.is_file():
        try:
            existing = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = None
        if (
            isinstance(existing, dict)
            and existing.get("status") == "completed"
            and existing.get("prompt_sha256") == prompt_sha256
        ):
            return _outcome_from_dict(existing)

    api_key = getattr(client, "_api_key", None)
    extra_secrets: tuple[str, ...] = (api_key,) if isinstance(api_key, str) and api_key else ()
    default_provider = _optional_nonempty_str(getattr(client, "provider", None))
    default_model = _optional_nonempty_str(getattr(client, "model", None))

    started = time.monotonic()
    with inference_context(
        run_id=run_id,
        stage="reflection",
        generation=generation,
        task_id="all",
        strategy="reflection",
        attempt_id=f"gen{generation}-reflection",
    ):
        try:
            response = _call_reflection_model(client, prompt)
        except Exception as exc:
            elapsed = max(0.0, time.monotonic() - started)
            outcome = ReflectionOutcome(
                generation=generation,
                status="inference_error",
                prompt_sha256=prompt_sha256,
                provider=default_provider,
                model=default_model,
                message_id=None,
                thread_id=None,
                usage={},
                elapsed_seconds=elapsed,
                observations=(),
                hypotheses=(),
                proposals=(),
                rejected_proposals=(),
                error_type=type(exc).__name__,
                error=_redact_secrets(str(exc), extra_secrets),
            )
            _atomic_write_json(checkpoint_path, outcome.to_dict())
            return outcome

    try:
        observations, hypotheses, proposals, rejected = parse_reflection_response(
            response["text"],
            generation=generation,
            valid_dev_task_ids=valid_dev_task_ids,
            max_proposals=max_proposals,
        )
    except (ValueError, TypeError) as exc:
        outcome = ReflectionOutcome(
            generation=generation,
            status="parse_error",
            prompt_sha256=prompt_sha256,
            provider=response.get("provider"),
            model=response.get("model"),
            message_id=response.get("message_id"),
            thread_id=response.get("thread_id"),
            usage=dict(response.get("usage") or {}),
            elapsed_seconds=float(response.get("elapsed_seconds", time.monotonic() - started)),
            observations=(),
            hypotheses=(),
            proposals=(),
            rejected_proposals=(),
            error_type=type(exc).__name__,
            error=_redact_secrets(str(exc), extra_secrets),
        )
        _atomic_write_json(checkpoint_path, outcome.to_dict())
        return outcome

    outcome = ReflectionOutcome(
        generation=generation,
        status="completed",
        prompt_sha256=prompt_sha256,
        provider=response.get("provider"),
        model=response.get("model"),
        message_id=response.get("message_id"),
        thread_id=response.get("thread_id"),
        usage=dict(response.get("usage") or {}),
        elapsed_seconds=float(response.get("elapsed_seconds", time.monotonic() - started)),
        observations=observations,
        hypotheses=hypotheses,
        proposals=proposals,
        rejected_proposals=rejected,
        error_type=None,
        error=None,
    )
    _atomic_write_json(checkpoint_path, outcome.to_dict())
    return outcome
