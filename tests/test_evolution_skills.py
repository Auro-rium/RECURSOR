"""Offline unit tests for RECURSOR Day 3 skills, retrieval, prompts, and snapshots."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from recursor.evolution.prompts import (
    compose_generation_prompt,
    compose_reflection_prompt,
    sha256_text,
)
from recursor.evolution.retrieval import (
    MAX_RETRIEVED_SKILLS,
    extract_dev_feedback,
    format_feedback_block,
    retrieve_skills,
)
from recursor.evolution.skills import (
    Skill,
    SkillRegistry,
    VALID_STATUSES,
    make_skill_id,
    unified_diff,
)
from recursor.evolution.snapshots import (
    build_snapshot,
    verify_snapshot,
    write_snapshot,
)


def _make_skill(
    skill_id: str | None = None,
    *,
    title: str = "Coalesced Tile Load",
    status: str = "proposed",
    family: str = "memory_layout",
    tags: list[str] | tuple[str, ...] | None = None,
    origin_task_id: str = "CUDA/185",
    origin_case_id: str | None = None,
    origin_source: str | None = None,
    parent_id: str | None = None,
    origin_generation: int = 1,
    recommended_strategies: tuple[str, ...] = ("memory",),
    body: str = "Prefer vectorized coalesced global loads into shared memory.",
    evidence: dict | None = None,
    validation: dict | None = None,
) -> Skill:
    sid = skill_id or make_skill_id(title, origin_generation)
    return Skill(
        skill_id=sid,
        title=title,
        status=status,
        family=family,
        tags=tuple(tags if tags is not None else ("coalescing", "memory")),
        origin_task_id=origin_task_id,
        origin_case_id=origin_case_id,
        origin_source=origin_source,
        parent_id=parent_id,
        origin_generation=origin_generation,
        recommended_strategies=recommended_strategies,
        body=body,
        evidence=dict(evidence or {}),
        validation=dict(validation) if validation is not None else None,
    )


class SkillRegistryTests(unittest.TestCase):
    def test_valid_statuses_contains_expected_lifecycle(self):
        for expected in ("proposed", "experimental", "validated", "rejected"):
            self.assertIn(expected, VALID_STATUSES)

    def test_skill_id_and_unified_diff_are_deterministic(self):
        id_a = make_skill_id("Shared Memory Padding", 2)
        id_b = make_skill_id("Shared Memory Padding", 2)
        self.assertEqual(id_a, id_b)
        self.assertEqual(id_a, "gen2-shared-memory-padding")

        diff = unified_diff("line1\nline2\n", "line1\nline2_opt\n")
        self.assertIn("-line2", diff)
        self.assertIn("+line2_opt", diff)

    def test_round_trip_markdown_and_dict(self):
        skill = _make_skill(
            title="Warp Shuffle Reduction",
            status="validated",
            family="reductions",
            tags=("warp", "shuffle", "reduction"),
            origin_task_id="CUDA/134",
            parent_id="gen0-root-skill",
            origin_generation=2,
            recommended_strategies=("parallel",),
            body="Use __shfl_down_sync within a warp before shared memory writes.",
            evidence={"speedup_pct": 18.5, "audit_status": "correct"},
            validation={"promoted": True, "gain_pct": 18.5},
        )
        as_dict = skill.to_dict()
        from_d = Skill.from_dict(as_dict)
        self.assertEqual(from_d.skill_id, skill.skill_id)
        self.assertEqual(from_d.title, skill.title)
        self.assertEqual(from_d.status, skill.status)
        self.assertEqual(from_d.family, skill.family)
        self.assertEqual(from_d.tags, skill.tags)
        self.assertEqual(from_d.origin_task_id, skill.origin_task_id)
        self.assertEqual(from_d.parent_id, skill.parent_id)
        self.assertEqual(from_d.body, skill.body)

        md = skill.to_markdown()
        self.assertIn(skill.skill_id, md)
        self.assertIn(skill.body, md)
        from_md = Skill.from_markdown(md)
        self.assertEqual(from_md.skill_id, skill.skill_id)
        self.assertEqual(from_md.title, skill.title)
        self.assertEqual(from_md.status, skill.status)
        self.assertEqual(from_md.family, skill.family)
        self.assertEqual(from_md.body, skill.body)

    def test_atomic_save_filter_hashes_and_get_key_error(self):
        with TemporaryDirectory() as tmp:
            registry = SkillRegistry(Path(tmp) / "skills")
            s1 = _make_skill(
                "skill-mem-1",
                title="Mem Coalesce",
                status="validated",
                family="memory_layout",
                tags=("coalescing", "t4"),
                origin_task_id="CUDA/185",
            )
            s2 = _make_skill(
                "skill-red-1",
                title="Warp Reduce",
                status="experimental",
                family="reductions",
                tags=("warp", "t4"),
                origin_task_id="CUDA/134",
            )
            registry.save(s1)
            registry.save(s2)

            # No leftover temporary files from atomic writes.
            leftovers = [p.name for p in (Path(tmp) / "skills").rglob("*.tmp")]
            self.assertEqual(leftovers, [])
            self.assertTrue(registry.index_path.is_file())

            self.assertEqual(registry.get("skill-mem-1").title, "Mem Coalesce")
            with self.assertRaises(KeyError):
                registry.get("does-not-exist")

            self.assertEqual(
                [s.skill_id for s in registry.list_skills(status="validated")],
                ["skill-mem-1"],
            )
            self.assertEqual(
                [s.skill_id for s in registry.list_skills(family="reductions")],
                ["skill-red-1"],
            )
            self.assertEqual(
                sorted(s.skill_id for s in registry.list_skills(tag="t4")),
                ["skill-mem-1", "skill-red-1"],
            )

            hashes = registry.hashes()
            self.assertIn("skill-mem-1", hashes)
            self.assertIn("skill-red-1", hashes)
            self.assertEqual(len(hashes["skill-mem-1"]), 64)

    def test_status_transition_rules_and_rejected_preservation(self):
        with TemporaryDirectory() as tmp:
            registry = SkillRegistry(Path(tmp) / "skills")
            s_ok = _make_skill("skill-ok", status="proposed")
            registry.save(s_ok)

            # proposed -> experimental -> validated
            registry.update_status("skill-ok", "experimental", target_transfer_task_id="CUDA/207")
            self.assertEqual(registry.get("skill-ok").status, "experimental")
            registry.update_status("skill-ok", "validated", validation={"promoted": True})
            self.assertEqual(registry.get("skill-ok").status, "validated")

            # proposed -> rejected; rejected cannot silently become validated.
            s_bad = _make_skill("skill-bad", status="proposed", title="Bad Idea")
            registry.save(s_bad)
            registry.update_status("skill-bad", "rejected", validation={"reason": "regression"})
            self.assertEqual(registry.get("skill-bad").status, "rejected")

            with self.assertRaises(ValueError):
                registry.update_status("skill-bad", "validated")

            # Rejected skill must remain permanently preserved in registry.
            self.assertEqual(registry.get("skill-bad").status, "rejected")
            all_ids = {s.skill_id for s in registry.list_skills()}
            self.assertIn("skill-bad", all_ids)

    def test_secret_rejection_in_evidence_validation_and_body(self):
        for bad_field in ("api_key", "BACKBOARD_API_KEY", "kaggle_key", "authorization"):
            with self.subTest(bad_field=bad_field):
                with self.assertRaises(ValueError):
                    _make_skill(
                        f"skill-secret-{bad_field.lower()}",
                        evidence={bad_field: "super-secret-value"},
                    )
                with self.assertRaises(ValueError):
                    _make_skill(
                        f"skill-val-{bad_field.lower()}",
                        validation={bad_field: "super-secret-value"},
                    )

        with self.assertRaises(ValueError):
            _make_skill(
                "skill-body-secret",
                body="Leak token sk-abcdefghijklmnopqrstuvwxyz123456",
            )

    def test_export_dna_nodes_edges_counts_and_diffs(self):
        with TemporaryDirectory() as tmp:
            registry = SkillRegistry(Path(tmp) / "skills")
            root = _make_skill(
                "skill-root",
                title="Root Skill",
                status="validated",
                origin_source="__global__ void k() { out[0] = 1; }\n",
                body="Base rule v1.\n",
                origin_generation=1,
            )
            child = _make_skill(
                "skill-child",
                title="Child Skill",
                status="rejected",
                parent_id="skill-root",
                origin_source="__global__ void k() { out[0] = 1; }\n",
                body="Base rule v1.\nAdded speculative unroll.\n",
                origin_generation=2,
            )
            registry.save(root)
            registry.save(child)

            dna = registry.export_dna(
                candidate_sources={
                    "skill-child": "__global__ void k() { out[0] = 2; }\n",
                }
            )
            self.assertIn("nodes", dna)
            self.assertIn("edges", dna)
            self.assertIn("counts", dna)
            self.assertIn("diffs", dna)
            node_ids = {n["skill_id"] for n in dna["nodes"]}
            self.assertEqual(node_ids, {"skill-root", "skill-child"})

            self.assertTrue(
                any(
                    e.get("from") == "skill-root" and e.get("to") == "skill-child"
                    for e in dna["edges"]
                )
            )
            self.assertEqual(dna["counts"]["by_status"]["validated"], 1)
            self.assertEqual(dna["counts"]["by_status"]["rejected"], 1)
            self.assertEqual(dna["counts"]["diffs"], 1)
            self.assertIn("+__global__ void k() { out[0] = 2; }", dna["diffs"][0]["unified_diff"])


class RetrievalTests(unittest.TestCase):
    def test_max_retrieved_skills_constant_is_three(self):
        self.assertEqual(MAX_RETRIEVED_SKILLS, 3)

    def test_empty_registry_returns_empty_list(self):
        with TemporaryDirectory() as tmp:
            registry = SkillRegistry(Path(tmp) / "skills")
            result = retrieve_skills(
                {"task_id": "CUDA/185", "family": "memory_layout", "tags": ["coalescing"]},
                registry,
            )
            self.assertEqual(result, [])

    def test_only_validated_skills_returned_by_default(self):
        with TemporaryDirectory() as tmp:
            registry = SkillRegistry(Path(tmp) / "skills")
            for status in ("proposed", "experimental", "rejected", "validated"):
                registry.save(
                    _make_skill(
                        f"skill-{status}",
                        title=f"Skill {status}",
                        status=status,
                        family="memory_layout",
                        tags=("coalescing",),
                        origin_task_id="CUDA/207",
                    )
                )
            selected = retrieve_skills(
                {"task_id": "CUDA/185", "family": "memory_layout", "tags": ["coalescing"]},
                registry,
            )
            self.assertEqual([r.skill.skill_id for r in selected], ["skill-validated"])

    def test_deterministic_ranking_and_hard_cap_at_three(self):
        with TemporaryDirectory() as tmp:
            registry = SkillRegistry(Path(tmp) / "skills")
            for idx in range(6):
                registry.save(
                    _make_skill(
                        f"skill-{idx}",
                        title=f"Skill {idx}",
                        status="validated",
                        family="memory_layout" if idx < 4 else "reductions",
                        tags=("coalescing", "vectorize") if idx in (1, 2, 3) else ("misc",),
                        origin_task_id=f"CUDA/{100 + idx}",
                        origin_generation=idx,
                    )
                )
            task = {"task_id": "CUDA/185", "family": "memory_layout", "tags": ["coalescing", "vectorize"]}
            run_a = retrieve_skills(task, registry, limit=3)
            run_b = retrieve_skills(task, registry, limit=3)
            self.assertEqual(len(run_a), 3)
            self.assertEqual([r.skill.skill_id for r in run_a], [r.skill.skill_id for r in run_b])
            with self.assertRaises(ValueError):
                retrieve_skills(task, registry, limit=10)

    def test_exclude_origin_task_skips_origin(self):
        with TemporaryDirectory() as tmp:
            registry = SkillRegistry(Path(tmp) / "skills")
            registry.save(
                _make_skill(
                    "skill-origin",
                    status="validated",
                    family="memory_layout",
                    origin_task_id="CUDA/185",
                )
            )
            registry.save(
                _make_skill(
                    "skill-other",
                    status="validated",
                    family="memory_layout",
                    origin_task_id="CUDA/207",
                )
            )
            selected = retrieve_skills(
                {"task_id": "CUDA/185", "family": "memory_layout"},
                registry,
                exclude_origin_task=True,
            )
            ids = [r.skill.skill_id for r in selected]
            self.assertNotIn("skill-origin", ids)
            self.assertIn("skill-other", ids)

    def test_extract_dev_feedback_excludes_code_redacts_secrets_and_orders(self):
        case_results = [
            {
                "case_id": "c-slow",
                "task_id": "CUDA/185",
                "status": "correct",
                "median_ms": 12.0,
                "speedup_vs_ref": 0.75,
                "source": "__global__ void secret_candidate() {}",
                "reference_source": "__global__ void secret_ref() {}",
            },
            {
                "case_id": "c-timeout",
                "task_id": "CUDA/185",
                "status": "timeout",
                "error": "Kernel exceeded limit with api_key=sk-live-1234567890",
            },
            {
                "case_id": "c-incorrect",
                "task_id": "CUDA/185",
                "status": "incorrect",
                "test_log": "Output mismatch at index 7",
            },
            {
                "case_id": "c-compile",
                "task_id": "CUDA/185",
                "status": "compile_error",
                "compile_log": "nvcc failed: undefined identifier foo",
            },
            {
                "case_id": "c-audit",
                "task_id": "CUDA/185",
                "status": "correct",
            },
        ]
        audit_results = {
            "c-audit": {
                "task_id": "CUDA/185",
                "status": "incorrect",
                "reason": "Sentinel audit failed for CUDA/185",
            }
        }
        feedback = extract_dev_feedback(
            "CUDA/185",
            case_results,
            audit_results=audit_results,
            max_items=5,
        )
        serialized = json.dumps(feedback)

        # Must exclude raw source / reference code and redact secrets.
        self.assertNotIn("secret_candidate", serialized)
        self.assertNotIn("secret_ref", serialized)
        self.assertNotIn("sk-live-1234567890", serialized)

        # Ordered: audit > compile_error > incorrect > timeout > slow
        kinds = [item["category"] for item in feedback]
        self.assertEqual(
            kinds,
            ["audit_failure", "compile_error", "incorrect", "timeout", "slow_correct"],
        )

        block = format_feedback_block(feedback)
        self.assertIn("hypothes", block.lower())
        self.assertNotIn("secret_candidate", block)
        self.assertNotIn("sk-live-1234567890", block)


class PromptCompositionTests(unittest.TestCase):
    def test_sha256_text_matches_hashlib(self):
        text = "recursor day 3 prompt text"
        self.assertEqual(sha256_text(text), hashlib.sha256(text.encode("utf-8")).hexdigest())

    def test_held_out_task_strictly_rejected(self):
        with self.assertRaises(ValueError):
            compose_generation_prompt(
                "CUDA/172",
                "direct",
                base_prompt="Optimize CUDA/172 kernel.",
            )

    def test_dev_task_composes_prompt_and_returns_hashes(self):
        skill = _make_skill(
            "skill-dev-1",
            title="Shared Tile",
            status="validated",
            body="Use __shared__ tile buffers to reduce global traffic.",
        )
        result = compose_generation_prompt(
            "CUDA/185",
            "memory",
            base_prompt="Base prompt for CUDA/185.",
            retrieved_skills=[skill],
            feedback_items=[{"category": "slow_correct", "summary": "High global load latency"}],
        )
        self.assertIn("prompt", result)
        self.assertIn("prompt_sha256", result)
        self.assertIn("skill_ids", result)
        self.assertIn("skill_hashes", result)

        self.assertIn("Base prompt for CUDA/185.", result["prompt"])
        self.assertIn("memory", result["prompt"].lower())
        self.assertIn("Shared Tile", result["prompt"])
        self.assertIn("High global load latency", result["prompt"])
        self.assertEqual(result["prompt_sha256"], sha256_text(result["prompt"]))
        self.assertEqual(result["skill_ids"], ["skill-dev-1"])
        self.assertIn("skill-dev-1", result["skill_hashes"])

    def test_compose_reflection_prompt_rejects_forbidden_keys_and_caps_proposals(self):
        for forbidden in ("reference_source", "test_files", "api_key"):
            with self.subTest(forbidden=forbidden):
                with self.assertRaises(ValueError):
                    compose_reflection_prompt(
                        1,
                        [{"task_id": "CUDA/185", forbidden: "forbidden-content"}],
                        valid_dev_task_ids=["CUDA/185"],
                    )

        with self.assertRaises(ValueError):
            compose_reflection_prompt(
                1,
                [{"task_id": "CUDA/172", "solved": False}],
                valid_dev_task_ids=["CUDA/185"],
            )

        prompt_data = compose_reflection_prompt(
            1,
            [{"task_id": "CUDA/185", "solved": True, "speedup_vs_ref": 0.9}],
            max_proposals=9,
            valid_dev_task_ids=["CUDA/185", "CUDA/207"],
        )
        self.assertLessEqual(prompt_data["max_proposals"], 2)
        self.assertEqual(prompt_data["prompt_sha256"], sha256_text(prompt_data["prompt"]))


class SnapshotTests(unittest.TestCase):
    def test_deterministic_sha256_write_once_verify_and_secret_rejection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixed_ts = "2026-12-20T00:00:00+00:00"
            snap_a = build_snapshot(
                generation=1,
                run_id="day3-test",
                config={"model": "claude-haiku-5-5"},
                skill_registry_hashes={"skill-1": "a" * 64},
                validated_skill_ids=["skill-1"],
                rejected_skill_ids=[],
                proposed_skill_ids=[],
                metrics={"solved_tasks": 1},
                tasks_summary=[{"task_id": "CUDA/185", "solved": True}],
                created_at=fixed_ts,
            )
            snap_b = build_snapshot(
                generation=1,
                run_id="day3-test",
                config={"model": "claude-haiku-5-5"},
                skill_registry_hashes={"skill-1": "a" * 64},
                validated_skill_ids=["skill-1"],
                rejected_skill_ids=[],
                proposed_skill_ids=[],
                metrics={"solved_tasks": 1},
                tasks_summary=[{"task_id": "CUDA/185", "solved": True}],
                created_at=fixed_ts,
            )
            self.assertEqual(snap_a.snapshot_sha256, snap_b.snapshot_sha256)

            snap_path = root / "snapshots" / "gen1.json"
            write_snapshot(snap_path, snap_a)
            # Idempotent re-write of identical snapshot succeeds.
            write_snapshot(snap_path, snap_b)
            loaded = verify_snapshot(snap_path)
            self.assertEqual(loaded.snapshot_sha256, snap_a.snapshot_sha256)

            # Immutable write-once check rejects conflicting overwrite.
            conflicting = build_snapshot(
                generation=1,
                run_id="day3-test",
                config={"model": "claude-haiku-5-5"},
                skill_registry_hashes={"skill-1": "b" * 64},
                created_at=fixed_ts,
            )
            with self.assertRaises(ValueError):
                write_snapshot(snap_path, conflicting)

            # verify_snapshot catches tampered file on disk.
            payload = json.loads(snap_path.read_text(encoding="utf-8"))
            payload["metrics"]["solved_tasks"] = 999
            snap_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_snapshot(snap_path)

            # Forbidden secret keys rejected.
            with self.assertRaises(ValueError):
                build_snapshot(
                    generation=2,
                    run_id="day3-test",
                    config={"api_key": "secret-token"},
                )


if __name__ == "__main__":
    unittest.main()
