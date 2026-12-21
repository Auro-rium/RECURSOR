"""Durable Markdown-backed skill registry, validation, and DNA export."""

from __future__ import annotations

import copy
import difflib
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_STATUSES: tuple[str, ...] = (
    "proposed",
    "experimental",
    "validated",
    "rejected",
)

VALID_STRATEGIES: tuple[str, ...] = (
    "direct",
    "memory",
    "parallel",
)

ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "proposed": frozenset({"proposed", "experimental", "rejected"}),
    "experimental": frozenset({"experimental", "validated", "rejected"}),
    "validated": frozenset({"validated", "rejected"}),
    "rejected": frozenset({"rejected"}),
}

_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n\r?\n|\r?\n|\Z)(.*)\Z", re.DOTALL)
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_SAFE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")

_FORBIDDEN_KEY_EXACT: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "access_key",
        "access_token",
        "auth_token",
        "authorization",
        "bearer",
        "bearer_token",
        "client_secret",
        "credential",
        "credentials",
        "github_token",
        "hf_token",
        "id_token",
        "kaggle_key",
        "kaggle_token",
        "openai_api_key",
        "anthropic_api_key",
        "gemini_api_key",
        "passwd",
        "password",
        "private_key",
        "prompt",
        "prompt_raw",
        "raw_prompt",
        "refresh_token",
        "secret",
        "secret_key",
        "session_token",
        "system_prompt",
        "token",
        "user_prompt",
    }
)

_FORBIDDEN_KEY_SUBSTRINGS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "access_key",
    "access_token",
    "auth_token",
    "private_key",
    "secret_key",
    "client_secret",
    "refresh_token",
    "session_token",
    "raw_prompt",
    "system_prompt",
    "user_prompt",
    "password",
    "passwd",
)

_SECRET_VALUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_key_sk", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("kaggle_token", re.compile(r"\bKGAT_[A-Za-z0-9]{16,}")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{20,}")),
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _slugify(value: str) -> str:
    return _SLUG_RE.sub("-", value.strip().lower()).strip("-")


def make_skill_id(title: str, generation: int, suffix: str | None = None) -> str:
    """Create a deterministic lowercase skill ID slug."""
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
        raise ValueError(f"generation must be a non-negative integer, got {generation!r}")
    slug = _slugify(title) or "skill"
    parts = [f"gen{generation}", slug]
    if suffix is not None:
        cleaned_suffix = _slugify(str(suffix))
        if cleaned_suffix:
            parts.append(cleaned_suffix)
    return "-".join(parts)


def unified_diff(
    before_source: str,
    after_source: str,
    from_label: str = "before.cu",
    to_label: str = "after.cu",
) -> str:
    """Return a unified diff string between two source texts."""
    before_lines = before_source.splitlines(keepends=True)
    after_lines = after_source.splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=from_label,
            tofile=to_label,
        )
    )


def _validate_secret_string(text: str, path: str) -> None:
    for label, pattern in _SECRET_VALUE_PATTERNS:
        if pattern.search(text):
            raise ValueError(f"Forbidden secret pattern ({label}) detected at {path}")


def _validate_no_secrets(value: Any, path: str = "root") -> None:
    """Recursively reject forbidden secret/prompt key names and token patterns."""
    if isinstance(value, str):
        _validate_secret_string(value, path)
        return
    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key = str(raw_key)
            key_lower = key.strip().lower()
            normalized = key_lower.replace("-", "_")
            if normalized in _FORBIDDEN_KEY_EXACT or any(
                sub in normalized for sub in _FORBIDDEN_KEY_SUBSTRINGS
            ):
                raise ValueError(f"Forbidden secret/prompt key {key!r} detected at {path}.{key}")
            _validate_no_secrets(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple, set, frozenset)):
        for idx, item in enumerate(value):
            _validate_no_secrets(item, f"{path}[{idx}]")


def _normalize_tags(tags: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in tags:
        cleaned = str(raw).strip().lower()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return tuple(result)


def _normalize_str_tuple(items: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    result: list[str] = []
    for raw in items:
        cleaned = str(raw).strip()
        if cleaned:
            result.append(cleaned)
    return tuple(result)


def _normalize_strategies(strategies: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    normalized = _normalize_tags(strategies)
    invalid = [s for s in normalized if s not in VALID_STRATEGIES]
    if invalid:
        raise ValueError(
            f"Invalid recommended_strategies {invalid!r}; allowed: {VALID_STRATEGIES}"
        )
    return normalized


def _validate_skill_id(skill_id: str) -> str:
    cleaned = str(skill_id).strip()
    if not cleaned or not _SAFE_ID_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(
            f"Invalid skill_id {skill_id!r}; must match {_SAFE_ID_RE.pattern!r} without '..'"
        )
    return cleaned


def _compute_canonical_sha256(
    *,
    title: str,
    family: str,
    tags: tuple[str, ...],
    recommended_strategies: tuple[str, ...],
    failure_conditions: tuple[str, ...],
    summary: str,
    body: str,
    origin_task_id: str,
    parent_id: str | None,
) -> str:
    payload = {
        "title": title,
        "family": family,
        "tags": list(tags),
        "recommended_strategies": list(recommended_strategies),
        "failure_conditions": list(failure_conditions),
        "summary": summary,
        "body": body,
        "origin_task_id": origin_task_id,
        "parent_id": parent_id,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class Skill:
    """Versioned optimization skill persisted as JSON-frontmatter Markdown."""

    skill_id: str
    title: str
    version: int = 1
    status: str = "proposed"
    parent_id: str | None = None
    family: str = "general"
    tags: tuple[str, ...] = ()
    origin_task_id: str = ""
    origin_case_id: str | None = None
    origin_generation: int = 0
    origin_source_sha256: str | None = None
    origin_source: str | None = None
    target_transfer_task_id: str | None = None
    recommended_strategies: tuple[str, ...] = ()
    failure_conditions: tuple[str, ...] = ()
    evidence: dict[str, Any] = field(default_factory=dict)
    hypotheses: tuple[str, ...] = ()
    validation: dict[str, Any] | None = None
    summary: str = ""
    body: str = ""
    created_at: str = field(default_factory=_utc_now_iso)
    updated_at: str = field(default_factory=_utc_now_iso)
    content_sha256: str = ""

    def __post_init__(self) -> None:
        self.skill_id = _validate_skill_id(self.skill_id)
        self.title = str(self.title).strip()
        if not self.title:
            raise ValueError("title must be a non-empty string")
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise ValueError(f"version must be an integer >= 1, got {self.version!r}")
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid status {self.status!r}; allowed: {VALID_STATUSES}")
        if self.parent_id is not None:
            self.parent_id = _validate_skill_id(self.parent_id)
        self.family = str(self.family).strip().lower() or "general"
        self.tags = _normalize_tags(self.tags)
        self.origin_task_id = str(self.origin_task_id).strip()
        if not self.origin_task_id:
            raise ValueError("origin_task_id must be a non-empty string")
        if (
            isinstance(self.origin_generation, bool)
            or not isinstance(self.origin_generation, int)
            or self.origin_generation < 0
        ):
            raise ValueError(
                f"origin_generation must be a non-negative integer, got {self.origin_generation!r}"
            )
        if self.origin_case_id is not None:
            cleaned_case = str(self.origin_case_id).strip()
            self.origin_case_id = cleaned_case or None
        if self.target_transfer_task_id is not None:
            cleaned_target = str(self.target_transfer_task_id).strip()
            self.target_transfer_task_id = cleaned_target or None
        self.recommended_strategies = _normalize_strategies(self.recommended_strategies)
        self.failure_conditions = _normalize_str_tuple(self.failure_conditions)
        self.hypotheses = _normalize_str_tuple(self.hypotheses)

        if not isinstance(self.evidence, Mapping):
            raise ValueError("evidence must be a mapping")
        self.evidence = copy.deepcopy(dict(self.evidence))
        if self.validation is not None:
            if not isinstance(self.validation, Mapping):
                raise ValueError("validation must be a mapping or None")
            self.validation = copy.deepcopy(dict(self.validation))

        self.summary = str(self.summary)
        self.body = str(self.body)
        self.created_at = str(self.created_at).strip() or _utc_now_iso()
        self.updated_at = str(self.updated_at).strip() or self.created_at

        # Secret guard checks on metadata, evidence, validation, and text fields.
        _validate_no_secrets(self.evidence, path=f"skill[{self.skill_id}].evidence")
        if self.validation is not None:
            _validate_no_secrets(self.validation, path=f"skill[{self.skill_id}].validation")
        _validate_secret_string(self.title, f"skill[{self.skill_id}].title")
        _validate_secret_string(self.summary, f"skill[{self.skill_id}].summary")
        _validate_secret_string(self.body, f"skill[{self.skill_id}].body")
        _validate_no_secrets(self.tags, path=f"skill[{self.skill_id}].tags")
        _validate_no_secrets(
            self.failure_conditions, path=f"skill[{self.skill_id}].failure_conditions"
        )
        _validate_no_secrets(self.hypotheses, path=f"skill[{self.skill_id}].hypotheses")

        computed_hash = self.compute_content_sha256()
        if not self.content_sha256:
            self.content_sha256 = computed_hash

    def compute_content_sha256(self) -> str:
        """Compute the canonical SHA-256 hash of the skill's semantic content."""
        return _compute_canonical_sha256(
            title=self.title,
            family=self.family,
            tags=self.tags,
            recommended_strategies=self.recommended_strategies,
            failure_conditions=self.failure_conditions,
            summary=self.summary,
            body=self.body,
            origin_task_id=self.origin_task_id,
            parent_id=self.parent_id,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the skill to a plain JSON-serializable dictionary."""
        return {
            "skill_id": self.skill_id,
            "title": self.title,
            "version": self.version,
            "status": self.status,
            "parent_id": self.parent_id,
            "family": self.family,
            "tags": list(self.tags),
            "origin_task_id": self.origin_task_id,
            "origin_case_id": self.origin_case_id,
            "origin_generation": self.origin_generation,
            "origin_source_sha256": self.origin_source_sha256,
            "origin_source": self.origin_source,
            "target_transfer_task_id": self.target_transfer_task_id,
            "recommended_strategies": list(self.recommended_strategies),
            "failure_conditions": list(self.failure_conditions),
            "evidence": copy.deepcopy(self.evidence),
            "hypotheses": list(self.hypotheses),
            "validation": copy.deepcopy(self.validation) if self.validation is not None else None,
            "summary": self.summary,
            "body": self.body,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "content_sha256": self.content_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Skill:
        """Deserialize a Skill from a dictionary."""
        if not isinstance(data, Mapping):
            raise ValueError("Skill data must be a mapping")
        now = _utc_now_iso()
        return cls(
            skill_id=data["skill_id"],
            title=data["title"],
            version=int(data.get("version", 1)),
            status=str(data.get("status", "proposed")),
            parent_id=data.get("parent_id"),
            family=str(data.get("family", "general")),
            tags=tuple(data.get("tags", ())),
            origin_task_id=data["origin_task_id"],
            origin_case_id=data.get("origin_case_id"),
            origin_generation=int(data.get("origin_generation", 0)),
            origin_source_sha256=data.get("origin_source_sha256"),
            origin_source=data.get("origin_source"),
            target_transfer_task_id=data.get("target_transfer_task_id"),
            recommended_strategies=tuple(data.get("recommended_strategies", ())),
            failure_conditions=tuple(data.get("failure_conditions", ())),
            evidence=dict(data.get("evidence") or {}),
            hypotheses=tuple(data.get("hypotheses", ())),
            validation=dict(data["validation"]) if data.get("validation") is not None else None,
            summary=str(data.get("summary", "")),
            body=str(data.get("body", "")),
            created_at=str(data.get("created_at") or now),
            updated_at=str(data.get("updated_at") or data.get("created_at") or now),
            content_sha256=str(data.get("content_sha256", "")),
        )

    def to_markdown(self) -> str:
        """Serialize as Markdown with lossless JSON frontmatter."""
        metadata = self.to_dict()
        body = metadata.pop("body", "")
        frontmatter = json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False)
        return f"---\n{frontmatter}\n---\n\n{body}"

    @classmethod
    def from_markdown(cls, text: str) -> Skill:
        """Parse a Skill from JSON-frontmatter Markdown."""
        match = _FRONTMATTER_RE.match(text)
        if not match:
            raise ValueError("Invalid skill Markdown: missing JSON frontmatter delimited by '---'")
        header_raw, body = match.groups()
        try:
            metadata = json.loads(header_raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid skill Markdown frontmatter JSON: {exc}") from exc
        if not isinstance(metadata, dict):
            raise ValueError("Skill Markdown frontmatter must decode to a JSON object")
        metadata["body"] = body
        return cls.from_dict(metadata)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class SkillRegistry:
    """File-backed registry storing skills as `<skills_dir>/<skill_id>.md`."""

    def __init__(self, skills_dir: Path | str) -> None:
        self.skills_dir = Path(skills_dir)

    @property
    def index_path(self) -> Path:
        return self.skills_dir / "index.json"

    def _skill_path(self, skill_id: str) -> Path:
        validated = _validate_skill_id(skill_id)
        return self.skills_dir / f"{validated}.md"

    def list_skills(
        self,
        *,
        status: str | None = None,
        tag: str | None = None,
        family: str | None = None,
    ) -> list[Skill]:
        """List skills sorted deterministically by `(origin_generation, skill_id)`."""
        if status is not None and status not in VALID_STATUSES:
            raise ValueError(f"Invalid status filter {status!r}; allowed: {VALID_STATUSES}")
        if not self.skills_dir.exists():
            return []

        tag_norm = tag.strip().lower() if tag is not None else None
        family_norm = family.strip().lower() if family is not None else None

        skills: list[Skill] = []
        for path in sorted(self.skills_dir.glob("*.md")):
            skill = Skill.from_markdown(path.read_text(encoding="utf-8"))
            if status is not None and skill.status != status:
                continue
            if tag_norm is not None and tag_norm not in skill.tags:
                continue
            if family_norm is not None and skill.family != family_norm:
                continue
            skills.append(skill)

        skills.sort(key=lambda s: (s.origin_generation, s.skill_id))
        return skills

    def get(self, skill_id: str) -> Skill:
        """Load a skill by ID, raising KeyError if not found."""
        path = self._skill_path(skill_id)
        if not path.is_file():
            raise KeyError(skill_id)
        return Skill.from_markdown(path.read_text(encoding="utf-8"))

    def exists(self, skill_id: str) -> bool:
        """Return True if a skill file exists for `skill_id`."""
        if not self.skills_dir.exists():
            return False
        try:
            path = self._skill_path(skill_id)
        except ValueError:
            return False
        return path.is_file()

    def _refresh_index(self) -> Path:
        skills = self.list_skills()
        hashes = {s.skill_id: s.content_sha256 for s in sorted(skills, key=lambda x: x.skill_id)}
        by_status = {s: 0 for s in VALID_STATUSES}
        for skill in skills:
            by_status[skill.status] += 1

        index_payload = {
            "schema_version": 1,
            "updated_at": _utc_now_iso(),
            "count": len(skills),
            "by_status": by_status,
            "hashes": hashes,
            "skills": [
                {
                    "skill_id": s.skill_id,
                    "title": s.title,
                    "version": s.version,
                    "status": s.status,
                    "parent_id": s.parent_id,
                    "family": s.family,
                    "tags": list(s.tags),
                    "origin_task_id": s.origin_task_id,
                    "origin_generation": s.origin_generation,
                    "content_sha256": s.content_sha256,
                    "updated_at": s.updated_at,
                }
                for s in skills
            ],
        }
        _atomic_write_text(
            self.index_path,
            json.dumps(index_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )
        return self.index_path

    def save(self, skill: Skill) -> Path:
        """Atomically persist a skill Markdown file and refresh `index.json`."""
        if not isinstance(skill, Skill):
            raise TypeError(f"Expected Skill instance, got {type(skill).__name__}")
        path = self._skill_path(skill.skill_id)
        _atomic_write_text(path, skill.to_markdown())
        self._refresh_index()
        return path

    def register_proposed(self, **kwargs: Any) -> Skill:
        """Create and save a skill forced into `status='proposed'` with fresh hash."""
        params = dict(kwargs)
        params["status"] = "proposed"
        params["content_sha256"] = ""
        now = _utc_now_iso()
        params.setdefault("created_at", now)
        params.setdefault("updated_at", params["created_at"])
        skill = Skill(**params)
        self.save(skill)
        return skill

    def update_status(
        self,
        skill_id: str,
        new_status: str,
        *,
        validation: dict[str, Any] | None = None,
        target_transfer_task_id: str | None = None,
        evidence_update: dict[str, Any] | None = None,
    ) -> Skill:
        """Transition a skill's status according to ALLOWED_TRANSITIONS."""
        if new_status not in VALID_STATUSES:
            raise ValueError(f"Invalid status {new_status!r}; allowed: {VALID_STATUSES}")

        current = self.get(skill_id)
        allowed = ALLOWED_TRANSITIONS[current.status]
        if new_status not in allowed:
            raise ValueError(
                f"Transition {current.status!r} -> {new_status!r} is not allowed for {skill_id!r}; "
                "rejected skills are retained permanently and must be superseded by a new version "
                "with parent_id"
            )

        merged_evidence = copy.deepcopy(current.evidence)
        if evidence_update is not None:
            if not isinstance(evidence_update, Mapping):
                raise ValueError("evidence_update must be a mapping")
            _validate_no_secrets(evidence_update, path=f"skill[{skill_id}].evidence_update")
            merged_evidence.update(copy.deepcopy(dict(evidence_update)))

        next_validation = current.validation
        if validation is not None:
            if not isinstance(validation, Mapping):
                raise ValueError("validation must be a mapping")
            _validate_no_secrets(validation, path=f"skill[{skill_id}].validation")
            next_validation = copy.deepcopy(dict(validation))

        next_target = (
            target_transfer_task_id
            if target_transfer_task_id is not None
            else current.target_transfer_task_id
        )

        updated = Skill(
            skill_id=current.skill_id,
            title=current.title,
            version=current.version,
            status=new_status,
            parent_id=current.parent_id,
            family=current.family,
            tags=current.tags,
            origin_task_id=current.origin_task_id,
            origin_case_id=current.origin_case_id,
            origin_generation=current.origin_generation,
            origin_source_sha256=current.origin_source_sha256,
            origin_source=current.origin_source,
            target_transfer_task_id=next_target,
            recommended_strategies=current.recommended_strategies,
            failure_conditions=current.failure_conditions,
            evidence=merged_evidence,
            hypotheses=current.hypotheses,
            validation=next_validation,
            summary=current.summary,
            body=current.body,
            created_at=current.created_at,
            updated_at=_utc_now_iso(),
            content_sha256=current.content_sha256,
        )
        self.save(updated)
        return updated

    def hashes(self) -> dict[str, str]:
        """Return `{skill_id: content_sha256}` sorted by skill_id."""
        skills = self.list_skills()
        return {s.skill_id: s.content_sha256 for s in sorted(skills, key=lambda x: x.skill_id)}

    def export_dna(self, *, candidate_sources: dict[str, str] | None = None) -> dict[str, Any]:
        """Export skill lineage graph and optional unified CUDA diffs."""
        skills = self.list_skills()
        sources = candidate_sources or {}

        by_status = {s: 0 for s in VALID_STATUSES}
        by_family: dict[str, int] = {}
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, str]] = []
        diffs: list[dict[str, str]] = []

        for skill in skills:
            by_status[skill.status] += 1
            by_family[skill.family] = by_family.get(skill.family, 0) + 1
            nodes.append(
                {
                    "skill_id": skill.skill_id,
                    "title": skill.title,
                    "version": skill.version,
                    "status": skill.status,
                    "parent_id": skill.parent_id,
                    "family": skill.family,
                    "tags": list(skill.tags),
                    "origin_task_id": skill.origin_task_id,
                    "origin_case_id": skill.origin_case_id,
                    "origin_generation": skill.origin_generation,
                    "origin_source_sha256": skill.origin_source_sha256,
                    "target_transfer_task_id": skill.target_transfer_task_id,
                    "recommended_strategies": list(skill.recommended_strategies),
                    "content_sha256": skill.content_sha256,
                    "created_at": skill.created_at,
                    "updated_at": skill.updated_at,
                }
            )
            if skill.parent_id is not None:
                edges.append(
                    {
                        "from": skill.parent_id,
                        "to": skill.skill_id,
                        "relation": "derived_from",
                    }
                )

            if sources:
                before_source: str | None = skill.origin_source
                from_label = (
                    f"{skill.origin_case_id}.cu"
                    if skill.origin_case_id
                    else f"{skill.origin_task_id}.cu"
                )
                if before_source is None:
                    if skill.origin_case_id and skill.origin_case_id in sources:
                        before_source = sources[skill.origin_case_id]
                        from_label = f"{skill.origin_case_id}.cu"
                    elif skill.origin_task_id in sources:
                        before_source = sources[skill.origin_task_id]
                        from_label = f"{skill.origin_task_id}.cu"

                after_source: str | None = None
                to_label = f"{skill.skill_id}.cu"
                if skill.skill_id in sources:
                    after_source = sources[skill.skill_id]
                    to_label = f"{skill.skill_id}.cu"
                elif (
                    skill.target_transfer_task_id
                    and skill.target_transfer_task_id in sources
                ):
                    after_source = sources[skill.target_transfer_task_id]
                    to_label = f"{skill.target_transfer_task_id}.cu"

                if (
                    before_source is not None
                    and after_source is not None
                    and before_source != after_source
                ):
                    diffs.append(
                        {
                            "skill_id": skill.skill_id,
                            "from_label": from_label,
                            "to_label": to_label,
                            "unified_diff": unified_diff(
                                before_source,
                                after_source,
                                from_label=from_label,
                                to_label=to_label,
                            ),
                        }
                    )

        return {
            "schema_version": 1,
            "counts": {
                "total": len(skills),
                "by_status": by_status,
                "by_family": dict(sorted(by_family.items())),
                "edges": len(edges),
                "diffs": len(diffs),
            },
            "nodes": nodes,
            "edges": edges,
            "diffs": diffs,
        }


__all__ = [
    "ALLOWED_TRANSITIONS",
    "VALID_STATUSES",
    "VALID_STRATEGIES",
    "Skill",
    "SkillRegistry",
    "make_skill_id",
    "unified_diff",
]
