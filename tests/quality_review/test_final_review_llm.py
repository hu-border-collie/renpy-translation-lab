# -*- coding: utf-8 -*-
"""Tests for final-review LLM execution and resume (#255 PR B)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from quality_review import final_review as fr
from quality_review import final_review_llm as frl


def _unit(
    unit_id: str = "fr-u1",
    *,
    status: str = fr.STATUS_PENDING,
    items: list[dict] | None = None,
    context_digest: str = "ctx-1",
    model: str = "test-model",
) -> dict:
    if items is None:
        items = [
            {
                "id": "id-a",
                "identity_v2": "id-a",
                "file_rel_path": "a.rpy",
                "source": "Hello",
                "current_translation": "你好",
            },
            {
                "id": "id-b",
                "identity_v2": "id-b",
                "file_rel_path": "a.rpy",
                "source": "World",
                "current_translation": "世界",
            },
        ]
    items_digest = fr.digest_translation_items(items)
    item_ids = [i["id"] for i in items]
    input_digest = fr.compute_unit_input_digest(
        item_ids=item_ids,
        items_digest=items_digest,
        context_digest=context_digest,
        model=model,
        prompt_schema_version=fr.PROMPT_SCHEMA_VERSION,
        chunk_index=1,
        file_rel_path="a.rpy",
    )
    return {
        "unit_id": unit_id,
        "status": status,
        "file_rel_path": "a.rpy",
        "chunk_index": 1,
        "item_ids": item_ids,
        "item_count": len(items),
        "items": items,
        "items_digest": items_digest,
        "input_digest": input_digest,
        "context_digest": context_digest,
        "snapshot_digest": "snap-1",
        "model": model,
        "prompt_schema_version": fr.PROMPT_SCHEMA_VERSION,
        "error": "",
        "finding_count": 0,
        "completed_at": "",
    }


class PromptAndRequestTests(unittest.TestCase):
    def test_glossary_matches_whole_vocabulary_before_capping_unit_hits(self):
        import gemini_translate_batch as batch

        with tempfile.TemporaryDirectory() as tmp:
            glossary = Path(tmp) / "glossary.json"
            glossary.write_text(json.dumps({
                "normalize_map": {"Gate": "门", **{f"Filler {i}": str(i) for i in range(205)}},
                "preserve_terms": ["North Gate"],
            }), encoding="utf-8")
            terms = batch._load_final_review_glossary_terms(glossary)
            unit = _unit(items=[{"id": "gate", "source": "North Gate", "current_translation": "North Gate"}])
            prompt = frl.format_shared_review_context(unit, {"glossary_terms": terms})
            self.assertIn("Keep unchanged: North Gate", prompt)
            self.assertNotIn("Gate -> 门", prompt)
            many_hits = {"items": [{"source": f"Filler {i}"} for i in range(45)]}
            self.assertEqual(len(frl.glossary_hits_for_unit(many_hits, terms)),
                             frl.PROMPT_CONTEXT_GLOSSARY_HITS_LIMIT)

    def test_batch_request_key_is_unit_id(self):
        unit = _unit("fr-abc")
        row = frl.build_batch_request(unit, model="gemini-test")
        self.assertEqual(row["key"], "fr-abc")
        self.assertIn("request", row)
        self.assertEqual(
            row["request"]["generation_config"]["response_mime_type"],
            "application/json",
        )
        schema = row["request"]["generation_config"]["response_json_schema"]
        self.assertIn("findings", schema["properties"])

    def test_generation_config_filters_sampling_by_model(self):
        new_config = frl.build_generation_config(
            model="gemini/gemini-3.6-flash",
            temperature=0.4,
            thinking_level="minimal",
        )
        self.assertNotIn("temperature", new_config)
        self.assertIn("response_json_schema", new_config)
        self.assertEqual(
            new_config["thinking_config"]["thinking_level"],
            "MINIMAL",
        )

        old_config = frl.build_generation_config(
            model="gemini-3.1-flash-lite",
            temperature=0.4,
        )
        self.assertEqual(old_config["temperature"], 0.4)

    def test_user_prompt_injects_shared_context(self):
        unit = _unit()
        prompt = frl.build_user_prompt(
            unit,
            shared_context={
                "macro_setting": "第二人称称呼保持统一",
                "project_analysis_brief": "世界观：学院奇幻",
                "glossary_terms": [
                    {"source": "Hello", "target": "你好"},
                    {"source": "Unused", "target": "未用"},
                ],
            },
        )
        self.assertIn("简要上下文", prompt)
        self.assertIn("第二人称称呼保持统一", prompt)
        self.assertIn("世界观：学院奇幻", prompt)
        self.assertIn("Hello -> 你好", prompt)
        self.assertNotIn("Unused", prompt)


class ParseFindingsTests(unittest.TestCase):
    def test_parse_findings_and_strip_applied_claim(self):
        unit = _unit()
        text = json.dumps(
            {
                "findings": [
                    {
                        "item_id": "id-a",
                        "finding_type": "mistranslation",
                        "severity": "high",
                        "reason": "tone",
                        "suggested_revision": "您好",
                        "revision_state": "applied",
                    }
                ]
            },
            ensure_ascii=False,
        )
        findings, error = frl.parse_unit_findings(text, unit, model="m")
        self.assertEqual(error, "")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["finding_type"], "mistranslation")
        self.assertEqual(findings[0]["revision_state"], fr.REVISION_STATE_NONE)
        self.assertEqual(findings[0]["identity_v2"], "id-a")

    def test_empty_findings_is_success(self):
        unit = _unit()
        findings, error = frl.parse_unit_findings('{"findings":[]}', unit)
        self.assertEqual(error, "")
        self.assertEqual(findings, [])

    def test_malformed_json_is_error_not_zero_findings(self):
        unit = _unit()
        findings, error = frl.parse_unit_findings("not-json{{{", unit)
        self.assertTrue(error.startswith("failed_to_parse_model_json"))
        self.assertEqual(findings, [])

    def test_missing_findings_key_is_error(self):
        unit = _unit()
        findings, error = frl.parse_unit_findings('{"issues_count": 0}', unit)
        self.assertIn("missing findings", error)
        self.assertEqual(findings, [])

    def test_schema_missing_required_fields_marks_unit_failed(self):
        unit = _unit()
        cases = [
            (
                {"findings": [{"item_id": "id-a", "finding_type": "omission", "severity": "high"}]},
                "reason",
            ),
            (
                {"findings": [{"item_id": "id-a", "severity": "high", "reason": "x"}]},
                "finding_type",
            ),
            (
                {"findings": [{"item_id": "id-a", "finding_type": "omission", "reason": "x"}]},
                "severity",
            ),
        ]
        for payload, field in cases:
            with self.subTest(field=field):
                text = json.dumps(payload, ensure_ascii=False)
                findings, error = frl.parse_unit_findings(text, unit)
                self.assertEqual(findings, [])
                self.assertTrue(error.startswith("schema:"))
                self.assertIn(field, error)
                updated, updated_findings = frl.apply_unit_result(unit, response_text=text)
                self.assertEqual(updated["status"], fr.STATUS_FAILED)
                self.assertEqual(updated_findings, [])
                fr.assert_failure_not_done(updated)

    def test_schema_rejects_wrong_types_enums_and_unknown_items(self):
        unit = _unit()
        cases = [
            (
                {"item_id": 7, "finding_type": "omission", "severity": "high", "reason": "x"},
                "must be a non-empty string",
            ),
            (
                {"item_id": "id-a", "finding_type": ["omission"], "severity": "high", "reason": "x"},
                "must be a string",
            ),
            (
                {"item_id": "id-a", "finding_type": "typo", "severity": "high", "reason": "x"},
                "unsupported value",
            ),
            (
                {"item_id": "id-a", "finding_type": "omission", "severity": "urgent", "reason": "x"},
                "unsupported value",
            ),
            (
                {"item_id": "id-a", "finding_type": "omission", "severity": "high", "reason": 3},
                "must be a string",
            ),
            (
                {"item_id": "id-missing", "finding_type": "omission", "severity": "high", "reason": "x"},
                "unknown item_id",
            ),
        ]
        for finding, expected in cases:
            with self.subTest(expected=expected, finding=finding):
                text = json.dumps({"findings": [finding]}, ensure_ascii=False)
                findings, error = frl.parse_unit_findings(text, unit)
                self.assertEqual(findings, [])
                self.assertTrue(error.startswith("schema:"))
                self.assertIn(expected, error)

    def test_duplicate_exact_finding_rejected_but_same_item_variants_allowed(self):
        unit = _unit()
        base = {
            "item_id": "id-a",
            "finding_type": "terminology",
            "severity": "medium",
            "reason": "term mismatch",
        }
        findings, error = frl.parse_unit_findings(
            json.dumps({"findings": [base, dict(base)]}, ensure_ascii=False), unit
        )
        self.assertEqual(findings, [])
        self.assertTrue(error.startswith("duplicate_item:"))

        distinct = [
            base,
            {**base, "finding_type": "mistranslation"},
            {**base, "reason": "different reason"},
            {**base, "evidence": "different evidence"},
            {**base, "suggested_revision": "建议译名"},
        ]
        findings, error = frl.parse_unit_findings(
            json.dumps({"findings": distinct}, ensure_ascii=False), unit
        )
        self.assertEqual(error, "")
        self.assertEqual(len(findings), 5)

    def test_soft_aliases_remain_accepted_with_canonical_precedence(self):
        unit = _unit()
        payload = {
            "issues": [
                {
                    "id": "id-b",
                    "type": "Terminology",
                    "severity": "Medium",
                    "detail": "术语不一致",
                    "suggestion": "改用统一译名",
                }
            ]
        }
        findings, error = frl.parse_unit_findings(
            json.dumps(payload, ensure_ascii=False), unit
        )
        self.assertEqual(error, "")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["identity_v2"], "id-b")
        self.assertEqual(findings[0]["finding_type"], "terminology")
        self.assertEqual(findings[0]["severity"], "medium")
        self.assertEqual(findings[0]["reason"], "术语不一致")
        self.assertEqual(findings[0]["suggested_revision"], "改用统一译名")
        self.assertEqual(findings[0]["evidence"], "")

        # Canonical key wins even when empty (legacy behavior), and empty
        # canonical fields fall back to aliases the same way as before.
        canonical_empty = {
            "findings": [],
            "issues": [{"id": "id-a", "type": "omission", "severity": "high", "detail": "x"}],
        }
        findings, error = frl.parse_unit_findings(
            json.dumps(canonical_empty, ensure_ascii=False), unit
        )
        self.assertEqual(error, "")
        self.assertEqual(findings, [])

        alias_fallback = {
            "findings": [
                {
                    "item_id": "id-a",
                    "finding_type": "",
                    "type": "omission",
                    "severity": "high",
                    "reason": "x",
                }
            ]
        }
        findings, error = frl.parse_unit_findings(
            json.dumps(alias_fallback, ensure_ascii=False), unit
        )
        self.assertEqual(error, "")
        self.assertEqual(findings[0]["finding_type"], "omission")

    def test_ingest_failure_keeps_other_done_units_and_stable_reason_counts(self):
        units = [_unit("u1"), _unit("u2")]
        valid_text = json.dumps(
            {
                "findings": [
                    {
                        "item_id": "id-a",
                        "finding_type": "omission",
                        "severity": "high",
                        "reason": "missing",
                    }
                ]
            },
            ensure_ascii=False,
        )
        invalid_text = json.dumps(
            {
                "findings": [
                    {
                        "item_id": "id-a",
                        "finding_type": "omission",
                        "severity": "high",
                    }
                ]
            },
            ensure_ascii=False,
        )
        result = frl.ingest_result_rows(
            units,
            [
                {"key": "u1", "response_text": valid_text},
                {"key": "u2", "response_text": invalid_text},
            ],
        )
        by_id = {unit["unit_id"]: unit for unit in result["units"]}
        self.assertEqual(by_id["u1"]["status"], fr.STATUS_DONE)
        self.assertEqual(by_id["u1"]["finding_count"], 1)
        self.assertEqual(by_id["u2"]["status"], fr.STATUS_FAILED)
        self.assertTrue(str(by_id["u2"]["error"]).startswith("schema:"))
        self.assertEqual(result["summary"]["done_units"], 1)
        self.assertEqual(result["summary"]["failed_units"], 1)
        self.assertEqual(result["summary"]["reason_counts"], {"schema": 1})
        self.assertEqual(len(result["findings"]), 1)

    def test_apply_unit_result_failed_not_done(self):
        unit = _unit()
        updated, findings = frl.apply_unit_result(unit, response_text="{{{")
        self.assertEqual(updated["status"], fr.STATUS_FAILED)
        self.assertEqual(findings, [])
        self.assertNotEqual(updated["status"], fr.STATUS_DONE)
        fr.assert_failure_not_done(updated)

    def test_apply_unit_result_empty_findings_done(self):
        unit = _unit()
        updated, findings = frl.apply_unit_result(unit, response_text='{"findings":[]}')
        self.assertEqual(updated["status"], fr.STATUS_DONE)
        self.assertEqual(updated["finding_count"], 0)
        self.assertEqual(findings, [])


class ResumePlanTests(unittest.TestCase):
    def test_skip_done_same_digest(self):
        unit = fr.mark_unit_done(_unit(), finding_count=0)
        plan = frl.plan_units_for_run([unit], force=False, live_context_digest="ctx-1")
        self.assertEqual(plan["skip_count"], 1)
        self.assertEqual(plan["run_count"], 0)

    def test_force_reruns_done(self):
        unit = fr.mark_unit_done(_unit(), finding_count=0)
        plan = frl.plan_units_for_run([unit], force=True, live_context_digest="ctx-1")
        self.assertEqual(plan["run_count"], 1)
        self.assertEqual(plan["skip_count"], 0)
        self.assertEqual(plan["to_run"][0]["status"], fr.STATUS_PENDING)

    def test_failed_is_requed(self):
        unit = fr.mark_unit_failed(_unit(), "parse_error")
        plan = frl.plan_units_for_run([unit], force=False, live_context_digest="ctx-1")
        self.assertEqual(plan["run_count"], 1)

    def test_context_change_stales_done(self):
        unit = fr.mark_unit_done(_unit(context_digest="ctx-1"), finding_count=0)
        plan = frl.plan_units_for_run(
            [unit], force=False, live_context_digest="ctx-CHANGED"
        )
        self.assertEqual(plan["run_count"], 1)
        # Recomputed live digest differs → queued
        self.assertEqual(plan["to_run"][0]["status"], fr.STATUS_PENDING)

    def test_context_change_then_done_stays_skippable(self):
        unit = fr.mark_unit_done(_unit(context_digest="ctx-1"), finding_count=0)
        plan = frl.plan_units_for_run(
            [unit], force=False, live_context_digest="ctx-CHANGED"
        )
        self.assertEqual(plan["run_count"], 1)
        queued = plan["to_run"][0]
        updated, findings = frl.apply_unit_result(
            queued, response_text='{"findings":[]}'
        )
        self.assertEqual(updated["status"], fr.STATUS_DONE)
        self.assertEqual(findings, [])
        self.assertEqual(updated["input_digest"], queued["live_input_digest"])
        self.assertEqual(updated["context_digest"], "ctx-CHANGED")
        plan2 = frl.plan_units_for_run(
            [updated], force=False, live_context_digest="ctx-CHANGED"
        )
        self.assertEqual(plan2["run_count"], 0)
        self.assertEqual(plan2["skip_count"], 1)


class IngestRowsTests(unittest.TestCase):
    def test_ingest_mixed_done_and_failed(self):
        u1 = _unit("u1")
        u2 = _unit("u2")
        rows = [
            {
                "key": "u1",
                "response_text": json.dumps(
                    {
                        "findings": [
                            {
                                "item_id": "id-a",
                                "finding_type": "terminology",
                                "severity": "medium",
                                "reason": "term",
                            }
                        ]
                    }
                ),
            },
            {"key": "u2", "response_text": "not-json"},
        ]
        result = frl.ingest_result_rows([u1, u2], rows, model="m")
        by_id = {u["unit_id"]: u for u in result["units"]}
        self.assertEqual(by_id["u1"]["status"], fr.STATUS_DONE)
        self.assertEqual(by_id["u2"]["status"], fr.STATUS_FAILED)
        self.assertEqual(result["summary"]["done_units"], 1)
        self.assertEqual(result["summary"]["failed_units"], 1)
        self.assertEqual(result["summary"]["finding_count"], 1)
        self.assertEqual(result["summary"]["campaign_status"], fr.STATUS_FAILED)

    def test_missing_result_for_running_is_failed(self):
        u1 = dict(_unit("u1"), status=fr.STATUS_RUNNING)
        result = frl.ingest_result_rows([u1], [], model="m")
        self.assertEqual(result["units"][0]["status"], fr.STATUS_FAILED)
        self.assertIn("missing_result_row", result["units"][0]["error"])


class PackageResumeIngestTests(unittest.TestCase):
    def _write_package(self, tmp: str, units: list[dict], findings: list | None = None):
        items = []
        for unit in units:
            items.extend(unit.get("items") or [])
        readiness = fr.evaluate_readiness(
            pending_task_count=0, review_item_count=max(1, len(items))
        )
        snap = fr.build_context_snapshot(translation_items=items or [{"id": "x", "source": "s", "current_translation": "t"}])
        # Align unit digests with snap context when possible
        for unit in units:
            unit["context_digest"] = snap["context_digest"]
            unit["input_digest"] = fr.compute_unit_input_digest(
                item_ids=unit["item_ids"],
                items_digest=unit["items_digest"],
                context_digest=snap["context_digest"],
                model=unit.get("model") or "",
                prompt_schema_version=unit.get("prompt_schema_version") or fr.PROMPT_SCHEMA_VERSION,
                chunk_index=int(unit.get("chunk_index") or 0),
                file_rel_path=str(unit.get("file_rel_path") or ""),
            )
        package_dir = os.path.join(tmp, "fr_pkg")
        os.makedirs(package_dir, exist_ok=True)
        manifest = fr.build_campaign_manifest(
            package_dir=package_dir,
            display_name="test",
            snapshot=snap,
            units=units,
            readiness=readiness,
            model="test-model",
        )
        fr.write_campaign_package(
            package_dir,
            manifest=manifest,
            snapshot=snap,
            units=units,
            findings=findings or [],
        )
        return package_dir, snap

    def test_resume_skips_done_writes_only_pending_requests(self):
        done = fr.mark_unit_done(_unit("done-u", context_digest="will-replace"), finding_count=0)
        pending = _unit("pend-u", context_digest="will-replace")
        with tempfile.TemporaryDirectory() as tmp:
            package_dir, snap = self._write_package(tmp, [done, pending])
            result = frl.prepare_resume_requests(
                package_dir,
                force=False,
                live_context_digest=snap["context_digest"],
                model="test-model",
            )
            self.assertEqual(result["run_count"], 1)
            self.assertEqual(result["skip_count"], 1)
            self.assertEqual(result["to_run_unit_ids"], ["pend-u"])
            requests_path = Path(package_dir) / fr.REQUESTS_JSONL_FILENAME
            rows = [
                json.loads(line)
                for line in requests_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual([r["key"] for r in rows], ["pend-u"])

    def test_force_resume_all(self):
        done = fr.mark_unit_done(_unit("done-u"), finding_count=1)
        with tempfile.TemporaryDirectory() as tmp:
            package_dir, snap = self._write_package(tmp, [done])
            result = frl.prepare_resume_requests(
                package_dir,
                force=True,
                live_context_digest=snap["context_digest"],
            )
            self.assertEqual(result["run_count"], 1)
            self.assertEqual(result["skip_count"], 0)

    def test_resume_invalidates_prior_download_artifacts(self):
        pending = _unit("pend-u")
        with tempfile.TemporaryDirectory() as tmp:
            package_dir, snap = self._write_package(tmp, [pending])
            results_path = Path(package_dir) / "results.jsonl"
            results_path.write_text(
                json.dumps({"key": "old", "response_text": '{"findings":[]}'}) + "\n",
                encoding="utf-8",
            )
            (Path(package_dir) / "results.jsonl.sha256").write_text(
                "deadbeef\n", encoding="utf-8"
            )
            # Pretend a previous job finished and was downloaded.
            manifest_path = Path(package_dir) / fr.MANIFEST_FILENAME
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["job_name"] = "batches/old-job"
            manifest["result_jsonl_path"] = str(results_path)
            manifest["result_jsonl_sha256"] = "deadbeef"
            manifest["result_file_name"] = "files/old-result"
            manifest["uploaded_file_name"] = "files/old-upload"
            manifest["downloaded_at"] = "2020-01-01T00:00:00"
            manifest["cost_estimate"] = {"estimated_cost_max": 1.23}
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            result = frl.prepare_resume_requests(
                package_dir,
                force=False,
                live_context_digest=snap["context_digest"],
            )
            self.assertEqual(result["run_count"], 1)
            loaded = fr.load_campaign_package(package_dir)
            man = loaded["manifest"]
            self.assertEqual(man.get("job_name"), "")
            self.assertEqual(man.get("result_jsonl_path"), "")
            self.assertEqual(man.get("result_jsonl_sha256"), "")
            self.assertEqual(man.get("result_file_name"), "")
            self.assertEqual(man.get("uploaded_file_name"), "")
            self.assertNotIn("cost_estimate", man)
            self.assertNotIn("downloaded_at", man)
            self.assertFalse(results_path.is_file())
            backups = list(Path(package_dir).glob("results.jsonl.pre_resume_*"))
            self.assertEqual(len(backups), 1)

            with self.assertRaises(fr.FinalReviewError) as ctx:
                frl.ingest_results_into_package(package_dir)
            self.assertIn("stale results after resume", str(ctx.exception))

            # Without download timestamp / explicit path, auto ingest is blocked.
            restored = Path(package_dir) / "results.jsonl"
            restored.write_text(
                json.dumps({"key": "pend-u", "response_text": '{"findings":[]}'})
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(fr.FinalReviewError) as ctx2:
                frl.ingest_results_into_package(package_dir)
            self.assertIn("stale results after resume", str(ctx2.exception))

            # Explicit --result still works as an escape hatch.
            out = frl.ingest_results_into_package(
                package_dir,
                result_path=str(restored),
            )
            self.assertEqual(out["summary"]["done_units"], 1)

        # allow_stale_results escape hatch on a separate package
        with tempfile.TemporaryDirectory() as tmp2:
            pending2 = _unit("pend-2")
            package_dir2, snap2 = self._write_package(tmp2, [pending2])
            frl.prepare_resume_requests(
                package_dir2,
                force=False,
                live_context_digest=snap2["context_digest"],
            )
            restored2 = Path(package_dir2) / "results.jsonl"
            restored2.write_text(
                json.dumps({"key": "pend-2", "response_text": '{"findings":[]}'})
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(fr.FinalReviewError):
                frl.ingest_results_into_package(package_dir2)
            out2 = frl.ingest_results_into_package(
                package_dir2, allow_stale_results=True
            )
            self.assertEqual(out2["summary"]["done_units"], 1)

    def test_ingest_package_persists_findings(self):
        unit = _unit("u1")
        with tempfile.TemporaryDirectory() as tmp:
            package_dir, _snap = self._write_package(tmp, [unit])
            result_path = Path(package_dir) / "results.jsonl"
            result_path.write_text(
                json.dumps(
                    {
                        "key": "u1",
                        "response": {
                            "candidates": [
                                {
                                    "content": {
                                        "parts": [
                                            {
                                                "text": json.dumps(
                                                    {
                                                        "findings": [
                                                            {
                                                                "item_id": "id-a",
                                                                "finding_type": "omission",
                                                                "severity": "high",
                                                                "reason": "missing clause",
                                                            }
                                                        ]
                                                    }
                                                )
                                            }
                                        ]
                                    }
                                }
                            ]
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            out = frl.ingest_results_into_package(
                package_dir,
                result_path=str(result_path),
                model="m",
            )
            self.assertEqual(out["summary"]["done_units"], 1)
            self.assertEqual(out["summary"]["finding_count"], 1)
            loaded = fr.load_campaign_package(package_dir)
            self.assertEqual(loaded["units"][0]["status"], fr.STATUS_DONE)
            self.assertEqual(len(loaded["findings"]), 1)
            self.assertEqual(loaded["findings"][0]["finding_type"], "omission")

    def test_sync_generate_helper_zero_model_calls_on_resume_skip(self):
        unit = fr.mark_unit_done(_unit("u1"), finding_count=0)
        calls = {"n": 0}

        def gen(_system: str, _user: str) -> str:
            calls["n"] += 1
            return '{"findings":[]}'

        # force=False and done → no generate calls
        plan = frl.plan_units_for_run([unit], force=False, live_context_digest="ctx-1")
        self.assertEqual(plan["run_count"], 0)
        result = frl.run_units_with_generate(
            [unit], gen, force=False, live_context_digest="ctx-1"
        )
        self.assertEqual(calls["n"], 0)
        # units stay done
        self.assertEqual(result["units"][0]["status"], fr.STATUS_DONE)

        result2 = frl.run_units_with_generate(
            [unit], gen, force=True, live_context_digest="ctx-1"
        )
        self.assertEqual(calls["n"], 1)
        self.assertEqual(result2["units"][0]["status"], fr.STATUS_DONE)


class DiagnosticsCommandTests(unittest.TestCase):
    def test_diagnostics_lists_resume_and_ingest(self):
        from gui_qt.diagnostics_context import build_cli_commands

        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=r"C:\jobs\manifest.json",
            manifest={"mode": "final_review", "job_name": ""},
        )
        labels = [c.label for c in commands]
        self.assertIn("最终审校·续跑 requests", labels)
        self.assertIn("最终审校·摄入结果", labels)
        text = "\n".join(c.command for c in commands)
        self.assertIn("final-review-resume", text)
        self.assertIn("final-review-ingest-results", text)


if __name__ == "__main__":
    unittest.main()
