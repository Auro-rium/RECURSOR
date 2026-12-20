"""Backboard inference client for RECURSOR."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
import time
from typing import Any
import urllib.error
import urllib.request

BACKBOARD_MESSAGES_URL = "https://app.backboard.io/api/threads/messages"

_PREFERRED_FENCE_LANGS = frozenset({
    "cuda",
    "cu",
    "cuda-c",
    "cuda_c",
    "cpp",
    "c++",
    "cxx",
    "c",
    "cuh",
    "hpp",
    "h",
})

_NON_CODE_FENCE_LANGS = frozenset({
    "bash",
    "sh",
    "shell",
    "zsh",
    "console",
    "text",
    "txt",
    "plain",
    "plaintext",
    "markdown",
    "md",
    "json",
    "yaml",
    "yml",
    "toml",
    "xml",
    "output",
    "log",
})

_DIRECTIVE_RE = re.compile(
    r"(?m)^\s*#\s*(?:include|define|pragma|if|ifdef|ifndef)\b"
)
_CUDA_QUALIFIER_RE = re.compile(
    r"\b__(?:global|device|host|shared|constant|managed|launch_bounds__)__\b"
)
_C_DECL_OR_FUNC_RE = re.compile(
    r"(?m)(?:"
    r"\b(?:void|int|float|double|char|bool|long|short|unsigned|signed|size_t|"
    r"u?int(?:8|16|32|64)_t|dim3|cudaError_t|struct|class|template|namespace|"
    r"extern|static|inline|typedef|using|const|constexpr|auto|half|__half)\b"
    r"[^;{}\n]*[;{(]"
    r"|\breturn\b[^;\n]*;"
    r"|<<<[^>]+>>>"
    r")"
)
_FUNC_DEF_OPEN_RE = re.compile(r"\)\s*(?:const\s*)?(?:noexcept\s*)?\{")
_LINE_END_SEMI_RE = re.compile(r"(?m);\s*(?://.*)?$")
_UNFENCED_START_RE = re.compile(
    r"^\s*(?:#|//|/\*|"
    r"(?:__(?:global|device|host|shared|constant|managed|launch_bounds__|inline__|forceinline__)__|"
    r"extern|template|namespace|using|typedef|struct|class|enum|static|inline|const|constexpr|"
    r"void|int|float|double|char|bool|long|short|unsigned|signed|size_t|u?int(?:8|16|32|64)_t|"
    r"dim3|cudaError_t|auto|half|__half)\b)"
)


class BackboardError(RuntimeError):
    """Raised when Backboard inference fails or returns an invalid response."""


@dataclass(frozen=True)
class _CodeFence:
    lang: str
    body: str


def _parse_code_fences(text: str) -> list[_CodeFence]:
    """Extract fenced markdown code blocks and reject unclosed fences."""
    fences: list[_CodeFence] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_lang = ""
    body_lines: list[str] = []

    for line in text.splitlines():
        if not in_fence:
            stripped = line.lstrip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                marker_char = stripped[0]
                marker_len = len(stripped) - len(stripped.lstrip(marker_char))
                rest = stripped[marker_len:]
                # CommonMark: backtick fence info strings cannot contain backticks.
                if marker_len >= 3 and not (marker_char == "`" and "`" in rest):
                    in_fence = True
                    fence_char = marker_char
                    fence_len = marker_len
                    info = rest.strip().lower()
                    fence_lang = info.split()[0].split(":")[0] if info else ""
                    body_lines = []
                    continue
        else:
            stripped = line.strip()
            if (
                stripped
                and set(stripped) == {fence_char}
                and len(stripped) >= fence_len
            ):
                fences.append(
                    _CodeFence(lang=fence_lang, body="\n".join(body_lines).strip("\r\n"))
                )
                in_fence = False
                fence_char = ""
                fence_len = 0
                fence_lang = ""
                body_lines = []
                continue
            body_lines.append(line)

    if in_fence:
        raise BackboardError("Incomplete Backboard response: unclosed code fence")

    return fences


def _looks_like_code(text: str, *, allow_prose_prefix: bool = True) -> bool:
    """Return True if text appears to be valid C/C++/CUDA source code."""
    stripped = text.strip()
    if not stripped:
        return False

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, (dict, list)):
        return False

    if not allow_prose_prefix and not _UNFENCED_START_RE.match(stripped):
        return False

    has_braces = "{" in stripped and "}" in stripped
    if "{" in stripped and "}" not in stripped:
        return False

    has_directive = bool(_DIRECTIVE_RE.search(stripped))
    if has_directive and (";" in stripped or has_braces):
        return True

    if not has_braces:
        return False

    if not (_CUDA_QUALIFIER_RE.search(stripped) or _C_DECL_OR_FUNC_RE.search(stripped)):
        return False

    return bool(
        _CUDA_QUALIFIER_RE.search(stripped)
        or _FUNC_DEF_OPEN_RE.search(stripped)
        or _LINE_END_SEMI_RE.search(stripped)
    )


def _extract_code_source(content: str) -> str:
    """Extract candidate source code from a completed Backboard response."""
    fences = _parse_code_fences(content)
    if fences:
        preferred = [
            f.body
            for f in fences
            if f.lang in _PREFERRED_FENCE_LANGS and _looks_like_code(f.body)
        ]
        if preferred:
            return max(preferred, key=lambda s: len(s.strip()))

        untagged = [
            f.body
            for f in fences
            if f.lang == "" and _looks_like_code(f.body)
        ]
        if untagged:
            return max(untagged, key=lambda s: len(s.strip()))

        other_code = [
            f.body
            for f in fences
            if f.lang not in _NON_CODE_FENCE_LANGS and _looks_like_code(f.body)
        ]
        if other_code:
            return max(other_code, key=lambda s: len(s.strip()))

        raise BackboardError("Backboard response code fences did not contain valid source code")

    stripped = content.strip("\r\n")
    if _looks_like_code(stripped, allow_prose_prefix=False):
        return stripped

    raise BackboardError("Backboard response did not contain source code")


def _extract_usage(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize token usage metrics from Backboard response JSON."""
    usage: dict[str, Any] = {}
    raw_usage = data.get("usage")
    if isinstance(raw_usage, dict):
        usage.update(raw_usage)

    for key in (
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "prompt_tokens",
        "completion_tokens",
        "cached_input_tokens",
        "cache_write_input_tokens",
        "reasoning_tokens",
        "thinking_tokens",
        "cost_usd",
    ):
        value = data.get(key)
        if value is not None:
            usage.setdefault(key, value)

    context_usage = data.get("context_usage")
    if isinstance(context_usage, dict):
        usage.setdefault("context_usage", dict(context_usage))

    return usage


def _optional_nonempty_str(value: Any) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return None


def _read_error_body(exc: urllib.error.HTTPError, api_key: str) -> str:
    try:
        raw = exc.read()
    except Exception:
        return ""
    if not raw:
        return ""
    text = raw.decode("utf-8", errors="replace").strip() if isinstance(raw, (bytes, bytearray)) else str(raw).strip()
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    if len(text) > 500:
        return text[:500] + "..."
    return text


class BackboardClient:
    """Stateless Backboard inference client with fixed model and fresh threads."""

    def __init__(
        self,
        api_key: str,
        provider: str,
        model: str,
        timeout: float = 120.0,
        *,
        endpoint: str = BACKBOARD_MESSAGES_URL,
        telemetry=None,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("api_key must be a non-empty string")
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("provider must be a non-empty string")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ValueError("timeout must be a positive number")
        timeout_float = float(timeout)
        if not math.isfinite(timeout_float) or timeout_float <= 0:
            raise ValueError("timeout must be a positive finite number")
        if not isinstance(endpoint, str) or not endpoint.strip():
            raise ValueError("endpoint must be a non-empty string")

        self._api_key = api_key
        self.provider = provider.strip()
        self.model = model.strip()
        self.timeout = timeout_float
        self._endpoint = endpoint.strip()
        self.telemetry = telemetry

    def __repr__(self) -> str:
        return (
            f"BackboardClient(provider={self.provider!r}, "
            f"model={self.model!r}, timeout={self.timeout!r})"
        )

    def generate(self, prompt: str) -> dict[str, Any]:
        """Generate candidate CUDA source code in a fresh Backboard thread."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        observation: dict[str, Any] = {}
        started = time.monotonic()
        request_id = self.telemetry.start(self.provider, self.model, prompt) if self.telemetry else None
        try:
            result = self._generate(prompt, observation)
        except BaseException as exc:
            if request_id:
                self.telemetry.finish(request_id, "error", observation,
                                      elapsed_seconds=time.monotonic() - started, error_type=type(exc).__name__)
            raise
        if request_id:
            self.telemetry.finish(request_id, "completed", result, elapsed_seconds=time.monotonic() - started)
        return result

    def _generate(self, prompt: str, observation: dict[str, Any]) -> dict[str, Any]:

        payload = {
            "content": prompt,
            "llm_provider": self.provider,
            "model_name": self.model,
            "memory": "off",
            "web_search": "off",
            "stream": False,
        }
        request_body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url=self._endpoint,
            data=request_body,
            headers={
                "X-API-Key": self._api_key,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )

        start = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw_bytes = response.read()
        except urllib.error.HTTPError as exc:
            detail = _read_error_body(exc, self._api_key)
            raise BackboardError(
                f"Backboard API returned HTTP {exc.code}"
                + (f": {detail}" if detail else "")
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            detail = str(exc).replace(self._api_key, "[REDACTED]")
            raise BackboardError(f"Backboard API request failed: {detail}") from exc

        elapsed_seconds = max(0.0, time.monotonic() - start)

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

        # Preserve provider usage even if output validation later rejects this response.
        observation.update({
            "provider": _optional_nonempty_str(data.get("model_provider")) or _optional_nonempty_str(data.get("provider")) or self.provider,
            "model": _optional_nonempty_str(data.get("model_name")) or _optional_nonempty_str(data.get("model")) or self.model,
            "message_id": _optional_nonempty_str(data.get("message_id")),
            "thread_id": _optional_nonempty_str(data.get("thread_id")),
            "usage": _extract_usage(data),
        })

        status = data.get("status")
        if not isinstance(status, str) or status.strip().upper() != "COMPLETED":
            error_detail = data.get("error") or data.get("detail") or data.get("message")
            msg = f"Backboard response did not complete (status={status!r})"
            if error_detail:
                msg += f": {str(error_detail).replace(self._api_key, '[REDACTED]')}"
            raise BackboardError(msg)

        if data.get("error"):
            error_text = str(data["error"]).replace(self._api_key, "[REDACTED]")
            raise BackboardError(f"Backboard response reported error: {error_text}")

        content = data.get("content")
        if not isinstance(content, str) or not content.strip():
            raise BackboardError("Backboard response missing non-empty content")

        source = _extract_code_source(content)
        return {
            "source": source,
            **observation,
            "elapsed_seconds": elapsed_seconds,
        }
