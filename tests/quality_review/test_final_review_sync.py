"""Offline tests for final-review sync execution (#431 S3)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import MappingProxyType
from unittest import mock

from foundation import cli_contract
from quality_review.sync_dispatch import PendingDispatch, ReviewRecoveryError
from quality_review import final_review as fr
from quality_review import final_review_llm as fr_llm
from quality_review import final_review_sync as frs
import gemini_translate_batch as batch
from providers import model_profiles_editor as editor
from providers import model_routing_reader as routing_reader
import translator_runtime as runtime
from providers.sync_model_backend import SyncBackendError, SyncGenerationResult


def review_items(count: int = 3) -> list[dict]:
    return [
        {
            "id": f"id-{index}",
            "identity_v2": f"id-{index}",
            "file_rel_path": f"script_{index}.rpy",
            "source": f"source {index}",
            "current_translation": f"译文 {index}",
            "line_number": index + 1,
        }
        for index in range(count)
    ]


def build_package(root: str, *, count: int = 3, strategy: str = "sync") -> dict:
    items = review_items(count)
    snapshot = fr.build_context_snapshot(translation_items=items)
    units = fr.build_review_units(
        items,
        chunk_size=1,
        context_digest=snapshot["context_digest"],
        snapshot_digest=snapshot["snapshot_digest"],
        model="test-model",
    )
    readiness = fr.evaluate_readiness(
        pending_task_count=0,
        review_item_count=len(items),
        require_zero_pending=True,
    )
    manifest = fr.build_campaign_manifest(
        package_dir=root,
        display_name="test-sync-campaign",
        snapshot=snapshot,
        units=units,
        readiness=readiness,
        model="test-model",
        chunk_size=1,
        execution_strategy=strategy,
        input_jsonl_path="",
    )
    fr.write_campaign_package(
        root,
        manifest=manifest,
        snapshot=snapshot,
        units=units,
        findings=[],
    )
    return fr.load_campaign_package(root)


def response_for(unit: dict, *, with_finding: bool = False) -> str:
    findings = []
    if with_finding:
        findings.append(
            {
                "item_id": unit["items"][0]["id"],
                "finding_type": "style_drift",
                "severity": "low",
                "reason": "test finding",
            }
        )
    return json.dumps({"findings": findings}, ensure_ascii=False)


class SyncPayloadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _unit(self) -> dict:
        package_dir = os.path.join(self.tmp.name, "payload")
        return build_package(package_dir, count=1)["units"][0]

    def test_sync_payload_reuses_review_prompt_and_schema(self) -> None:
        unit = self._unit()
        payload = frs.build_sync_request_payload(
            unit,
            shared_context={"macro_setting": "macro text"},
            model="test-model",
            structured_output_mode="json_object",
        )

        self.assertIn("source 0", payload["contents"])
        self.assertIn("macro text", payload["contents"])
        self.assertTrue(payload["system_instruction"])
        config = payload["generation_config"]
        self.assertEqual(config["structured_output_mode"], "json_object")
        self.assertEqual(config["response_mime_type"], "application/json")
        self.assertIn("findings", config["response_json_schema"]["properties"])

    def test_sync_payload_requires_unit_id(self) -> None:
        with self.assertRaises(frs.FinalReviewSyncError):
            frs.build_sync_request_payload({})

    def test_mapping_proxy_shared_context_is_accepted(self) -> None:
        payload = frs.build_sync_request_payload(
            self._unit(),
            shared_context=MappingProxyType({"macro_setting": "proxy"}),
        )
        self.assertIn("proxy", payload["contents"])


class RunSyncCampaignTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _package_dir(self, name: str = "campaign") -> str:
        return os.path.join(self.tmp.name, name)

    def test_completes_units_and_skips_done_on_rerun(self) -> None:
        package_dir = self._package_dir()
        build_package(package_dir, count=3)
        seen: list[str] = []

        def generate(payload):
            seen.append(str(payload["contents"]))
            return {
                "response_text": json.dumps({"findings": []}),
                "provider": "fake",
                "model": "test-model",
                "usage_metadata": {"total_tokens": 3},
            }

        result = frs.run_sync_campaign(package_dir, generate=generate)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["run_count"], 3)
        self.assertEqual(result["done_delta"], 3)
        self.assertEqual(result["failed_delta"], 0)
        self.assertEqual(len(seen), 3)
        package = fr.load_campaign_package(package_dir)
        self.assertEqual(
            [unit["status"] for unit in package["units"]],
            [fr.STATUS_DONE, fr.STATUS_DONE, fr.STATUS_DONE],
        )

        result2 = frs.run_sync_campaign(package_dir, generate=generate)
        self.assertEqual(result2["status"], "no_work")
        self.assertEqual(result2["skip_count"], 3)
        self.assertEqual(len(seen), 3)

        result3 = frs.run_sync_campaign(package_dir, generate=generate, force=True)
        self.assertEqual(result3["status"], "completed")
        self.assertEqual(result3["done_delta"], 3)
        self.assertEqual(len(seen), 6)

    def test_live_context_change_converges_to_no_work(self) -> None:
        package_dir = self._package_dir()
        build_package(package_dir, count=2)
        calls = {"count": 0}

        def generate(_payload):
            calls["count"] += 1
            return {"response_text": json.dumps({"findings": []})}

        first = frs.run_sync_campaign(
            package_dir,
            generate=generate,
            live_context_digest="live-context-after-build",
        )
        self.assertEqual(first["status"], "completed")
        self.assertEqual(first["done_delta"], 2)

        second = frs.run_sync_campaign(
            package_dir,
            generate=generate,
            live_context_digest="live-context-after-build",
        )
        self.assertEqual(second["status"], "no_work")
        self.assertEqual(second["skip_count"], 2)
        self.assertEqual(calls["count"], 2)

    def test_records_findings_from_sync_responses(self) -> None:
        package_dir = self._package_dir()
        package = build_package(package_dir, count=2)
        units = {str(unit["unit_id"]): unit for unit in package["units"]}
        order = list(units)
        calls = {"index": 0}

        def generate(_payload):
            unit = units[order[calls["index"]]]
            calls["index"] += 1
            return {"response_text": response_for(unit, with_finding=True)}

        result = frs.run_sync_campaign(package_dir, generate=generate)

        self.assertEqual(result["finding_count"], 2)
        loaded = fr.load_campaign_package(package_dir)
        self.assertEqual(len(loaded["findings"]), 2)
        self.assertEqual(
            {finding["finding_type"] for finding in loaded["findings"]},
            {"style_drift"},
        )

    def test_resume_restores_finding_when_publication_stops_between_files(self) -> None:
        package_dir = self._package_dir()
        unit = build_package(package_dir, count=1)["units"][0]
        generate = mock.Mock(return_value={
            "response_text": response_for(unit, with_finding=True),
            "usage_metadata": {"total_tokens": 5},
            "request_metadata": {"Authorization": "Bearer FIXTURE-CREDENTIAL"},
            "response_payload": {"unneeded": "FIXTURE-CREDENTIAL"},
        })
        usage_recorder = mock.Mock()
        write_jsonl = fr_llm.atomic_write_jsonl

        def write_until_findings(path, rows, **kwargs):
            if Path(path).name == fr.FINDINGS_FILENAME:
                raise OSError("fixture: interrupted before publishing findings")
            return write_jsonl(path, rows, **kwargs)

        with mock.patch.object(fr_llm, "atomic_write_jsonl", side_effect=write_until_findings):
            with self.assertRaisesRegex(OSError, "interrupted"):
                frs.run_sync_campaign(
                    package_dir, generate=generate, usage_recorder=usage_recorder,
                )
        generate.assert_called_once()
        marker = Path(package_dir) / fr.SYNC_RESULT_CHECKPOINT_FILENAME
        saved = marker.read_text(encoding="utf-8")
        self.assertNotIn("FIXTURE-CREDENTIAL", saved)
        self.assertEqual(json.loads(saved)["result"]["row"]["usage_metadata"], {"total_tokens": 5})
        with self.assertRaisesRegex(fr.FinalReviewError, "pending publication"):
            fr.load_campaign_package(package_dir)
        with self.assertRaisesRegex(fr.FinalReviewError, "pending publication"):
            frs.run_sync_campaign(package_dir, generate=generate, dry_run=True)
        self.assertEqual(marker.read_text(encoding="utf-8"), saved)

        result = frs.run_sync_campaign(
            package_dir, generate=generate, usage_recorder=usage_recorder,
        )

        self.assertEqual(result["run_count"], 0)
        self.assertEqual(result["finding_count"], 1)
        generate.assert_called_once()
        usage_recorder.assert_called_once()
        self.assertFalse(marker.exists())
        published = fr.load_campaign_package(package_dir)
        self.assertEqual(published["units"][0]["status"], fr.STATUS_DONE)
        self.assertEqual(published["findings"][0]["identity_v2"], unit["items"][0]["id"])
        self.assertEqual(len(published["quality_findings"]), 1)

    def test_marker_write_failure_and_corruption_do_not_dispatch(self):
        package_dir = self._package_dir()
        build_package(package_dir, count=1)
        generate = mock.Mock()
        with mock.patch("execution.sync_response_checkpoint.atomic_write_json", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(ReviewRecoveryError, "No request sent"):
                frs.run_sync_campaign(package_dir, generate=generate)
        (Path(package_dir) / fr.SYNC_DISPATCH_FILENAME).write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ReviewRecoveryError, "Invalid"):
            frs.run_sync_campaign(package_dir, generate=generate)
        generate.assert_not_called()

    def test_pending_dispatch_rejects_symlink_before_reading(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / fr.SYNC_DISPATCH_FILENAME
            with (
                mock.patch("quality_review.sync_dispatch.os.path.lexists", return_value=True),
                mock.patch.object(Path, "is_symlink", return_value=True),
                mock.patch("quality_review.sync_dispatch.read_record") as read_record,
            ):
                with self.assertRaisesRegex(ReviewRecoveryError, "Invalid"):
                    PendingDispatch(marker, "scope", "")
            read_record.assert_not_called()

    def test_resolved_provider_model_does_not_drift_next_unit_dispatch(self):
        package_dir = self._package_dir()
        units = build_package(package_dir, count=2)["units"]

        def _interrupt_second(payload):
            if len(calls) == 0:
                calls.append(payload)
                return {
                    "response_text": response_for(units[0]),
                    "model": "gemini-3.1-pro-preview",
                }
            calls.append(payload)
            raise KeyboardInterrupt

        calls = []
        with self.assertRaises(KeyboardInterrupt):
            frs.run_sync_campaign(
                package_dir,
                generate=_interrupt_second,
                model="gemini-2.5-pro",
                thinking_level="low",
            )
        self.assertEqual(len(calls), 2)
        with self.assertRaisesRegex(ReviewRecoveryError, "outcome unknown") as caught:
            frs.run_sync_campaign(
                package_dir,
                generate=mock.Mock(),
                model="gemini-2.5-pro",
                thinking_level="low",
            )
        token = caught.exception.confirmation_token
        self.assertTrue(token)
        retry_generate = mock.Mock(return_value=response_for(units[1]))
        result = frs.run_sync_campaign(
            package_dir,
            generate=retry_generate,
            model="gemini-2.5-pro",
            thinking_level="low",
            retry_token=token,
        )
        self.assertEqual(result["attempted_unit_ids"], [units[1]["unit_id"]])
        self.assertEqual(result["done_delta"], 1)
        retry_generate.assert_called_once()

    def test_process_exit_before_receipt_requires_one_bound_confirmation(self):
        package_dir = self._package_dir()
        units = build_package(package_dir)["units"]
        child = """
import os, sys
from quality_review import final_review_sync as frs
frs.run_sync_campaign(sys.argv[1], generate=lambda _: os._exit(74), retry_token=sys.argv[2])
"""
        token = ""
        generate = mock.Mock(return_value=response_for(units[0]))
        for _ in range(2):
            process = subprocess.run(
                [sys.executable, "-B", "-c", child, package_dir, token],
                cwd=Path(__file__).resolve().parents[2], capture_output=True, timeout=30,
            )
            self.assertEqual(process.returncode, 74, process.stderr)
            with self.assertRaisesRegex(ReviewRecoveryError, "outcome unknown") as error:
                frs.run_sync_campaign(package_dir, generate=generate)
            old = token
            token = error.exception.confirmation_token
            self.assertNotEqual(old, token)
            for flags in ({"force": True}, {"retry_token": old or "0" * 64},
                          {"retry_token": token, "model": "different"}):
                with self.assertRaises(ReviewRecoveryError):
                    frs.run_sync_campaign(package_dir, generate=generate, **flags)
            generate.assert_not_called()
        result = frs.run_sync_campaign(package_dir, generate=generate, retry_token=token)
        self.assertEqual(result["attempted_unit_ids"], [units[0]["unit_id"]])
        self.assertEqual(result["deferred_count"], 2)
        with self.assertRaises(ReviewRecoveryError):
            frs.run_sync_campaign(package_dir, generate=generate, retry_token=token)
        generate.assert_called_once()

    def test_process_exit_during_publication_can_resume_without_provider(self) -> None:
        child = textwrap.dedent("""
            import os
            import sys
            from pathlib import Path
            from unittest.mock import patch
            from quality_review import final_review as fr, final_review_llm as fr_llm
            from quality_review import final_review_sync as frs

            phase = sys.argv[3]
            unlink = Path.unlink
            write_jsonl = fr_llm.atomic_write_jsonl

            def stop_before_checkpoint_cleanup(path, *args, **kwargs):
                if phase == "after-manifest" and path.name == fr.SYNC_RESULT_CHECKPOINT_FILENAME:
                    os._exit(73)
                return unlink(path, *args, **kwargs)

            def stop_before_findings(path, *args, **kwargs):
                if phase == "before-findings" and Path(path).name == fr.FINDINGS_FILENAME:
                    os._exit(73)
                return write_jsonl(path, *args, **kwargs)

            with (
                patch.object(Path, "unlink", stop_before_checkpoint_cleanup),
                patch.object(fr_llm, "atomic_write_jsonl", stop_before_findings),
            ):
                frs.run_sync_campaign(
                    sys.argv[1], generate=lambda _: {"response_text": sys.argv[2]},
                )
        """)
        for phase, status in (("before-findings", fr.STATUS_PENDING), ("after-manifest", fr.STATUS_DONE)):
            with self.subTest(phase=phase):
                package_dir = self._package_dir(phase)
                unit = build_package(package_dir, count=1)["units"][0]
                completed = subprocess.run(
                    [sys.executable, "-B", "-c", child, package_dir,
                     response_for(unit, with_finding=True), phase],
                    cwd=Path(__file__).resolve().parents[2],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(completed.returncode, 73, completed.stderr)
                paths = fr.resolve_campaign_paths(package_dir)
                self.assertEqual(fr.load_json_file(paths["manifest"])["status"], status)
                self.assertTrue(fr.sync_result_pending(paths["manifest"]))
                generate = mock.Mock(side_effect=AssertionError("resume must use the saved response"))
                result = frs.run_sync_campaign(package_dir, generate=generate)
                generate.assert_not_called()
                self.assertEqual(result["finding_count"], 1)
                self.assertFalse(fr.sync_result_pending(paths["manifest"]))

    def test_resume_refuses_a_saved_response_when_its_unit_was_edited(self) -> None:
        package_dir = self._package_dir()
        unit = build_package(package_dir, count=1)["units"][0]
        generate = mock.Mock(return_value=response_for(unit, with_finding=True))
        with mock.patch.object(
            fr_llm, "ingest_result_rows", side_effect=OSError("fixture: interrupted before ingest"),
        ):
            with self.assertRaisesRegex(OSError, "interrupted"):
                frs.run_sync_campaign(package_dir, generate=generate)
        unit["items"][0]["current_translation"] = "fixture edit after dispatch"
        paths = fr.resolve_campaign_paths(package_dir)
        fr.atomic_write_jsonl(paths["review_units"], [unit])

        with self.assertRaisesRegex(frs.FinalReviewSyncError, "changed after the sync result"):
            frs.run_sync_campaign(package_dir, generate=generate)
        generate.assert_called_once()
        self.assertTrue(fr.sync_result_pending(paths["manifest"]))
        self.assertEqual(fr.load_jsonl_file(paths["review_units"]), [unit])

    def test_read_does_not_mix_files_if_publication_finishes_during_read(self) -> None:
        package_dir = self._package_dir()
        unit = build_package(package_dir, count=1)["units"][0]
        load_jsonl = fr.load_jsonl_file
        published = False

        def read_during_publication(path):
            nonlocal published
            rows = load_jsonl(path)
            if Path(path).name == fr.REVIEW_UNITS_FILENAME and not published:
                published = True
                frs.run_sync_campaign(
                    package_dir, generate=lambda _: response_for(unit, with_finding=True),
                )
            return rows

        with mock.patch.object(fr, "load_jsonl_file", side_effect=read_during_publication):
            with self.assertRaisesRegex(fr.FinalReviewError, "changed while reading"):
                fr.load_campaign_package(package_dir)
        self.assertEqual(len(fr.load_campaign_package(package_dir)["findings"]), 1)

    def test_unit_failure_does_not_stop_later_units(self) -> None:
        package_dir = self._package_dir()
        build_package(package_dir, count=3)
        calls = {"count": 0}

        def generate(_payload):
            calls["count"] += 1
            if calls["count"] == 2:
                raise SyncBackendError("provider_error")
            return {"response_text": json.dumps({"findings": []})}

        result = frs.run_sync_campaign(package_dir, generate=generate)

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["run_count"], 3)
        self.assertEqual(result["done_delta"], 2)
        self.assertEqual(result["failed_delta"], 1)
        self.assertEqual(calls["count"], 3)
        statuses = [unit["status"] for unit in fr.load_campaign_package(package_dir)["units"]]
        self.assertEqual(statuses.count(fr.STATUS_DONE), 2)
        self.assertEqual(statuses.count(fr.STATUS_FAILED), 1)
        failed = next(
            unit
            for unit in fr.load_campaign_package(package_dir)["units"]
            if unit["status"] == fr.STATUS_FAILED
        )
        self.assertTrue(str(failed["error"]).startswith("sync_provider_error"))

    def test_systemic_failures_abort_campaign(self) -> None:
        for category in (
            "authentication",
            "missing_dependency",
            "unsupported_capability",
        ):
            with self.subTest(category=category):
                package_dir = self._package_dir(f"campaign-{category}")
                build_package(package_dir, count=3)
                calls = {"count": 0}

                def generate(_payload):
                    calls["count"] += 1
                    raise SyncBackendError(category)

                result = frs.run_sync_campaign(package_dir, generate=generate)

                self.assertEqual(result["status"], "aborted")
                self.assertEqual(result["abort_category"], category)
                self.assertEqual(calls["count"], 1)
                self.assertEqual(result["run_count"], 1)
                self.assertEqual(result["deferred_count"], 2)
                self.assertEqual(len(result["planned_unit_ids"]), 3)
                self.assertEqual(len(result["to_run_unit_ids"]), 3)
                self.assertEqual(len(result["attempted_unit_ids"]), 1)
                statuses = [
                    unit["status"]
                    for unit in fr.load_campaign_package(package_dir)["units"]
                ]
                self.assertEqual(statuses.count(fr.STATUS_FAILED), 1)
                self.assertEqual(statuses.count(fr.STATUS_PENDING), 2)

    def test_dry_run_and_limit_do_not_call_provider(self) -> None:
        package_dir = self._package_dir()
        build_package(package_dir, count=3)
        calls = {"count": 0}

        def generate(_payload):
            calls["count"] += 1
            return {"response_text": json.dumps({"findings": []})}

        dry = frs.run_sync_campaign(package_dir, generate=generate, dry_run=True, limit=1)
        self.assertEqual(dry["status"], "dry_run")
        self.assertEqual(dry["run_count"], 1)
        self.assertEqual(dry["deferred_count"], 2)
        self.assertEqual(len(dry["planned_unit_ids"]), 3)
        self.assertEqual(len(dry["to_run_unit_ids"]), 1)
        self.assertEqual(dry["attempted_unit_ids"], [])
        self.assertEqual(calls["count"], 0)

        limited = frs.run_sync_campaign(package_dir, generate=generate, limit=2)
        self.assertEqual(limited["run_count"], 2)
        self.assertEqual(limited["deferred_count"], 1)
        self.assertEqual(len(limited["planned_unit_ids"]), 3)
        self.assertEqual(len(limited["to_run_unit_ids"]), 2)
        self.assertEqual(len(limited["attempted_unit_ids"]), 2)
        self.assertEqual(calls["count"], 2)

    def test_negative_limit_is_rejected_without_provider_calls(self) -> None:
        package_dir = self._package_dir()
        build_package(package_dir, count=1)
        calls = {"count": 0}

        with self.assertRaises(frs.FinalReviewSyncError):
            frs.run_sync_campaign(
                package_dir,
                generate=lambda _payload: calls.__setitem__("count", calls["count"] + 1),
                limit=-1,
            )
        self.assertEqual(calls["count"], 0)

    def test_internal_payload_error_is_not_a_provider_failure(self) -> None:
        package_dir = self._package_dir()
        build_package(package_dir, count=1)
        package = fr.load_campaign_package(package_dir)
        units = [dict(package["units"][0])]
        units[0].pop("unit_id")
        fr.write_campaign_package(
            package_dir,
            manifest=dict(package["manifest"]),
            snapshot=dict(package["snapshot"]),
            units=units,
            findings=[],
        )

        with self.assertRaises(frs.FinalReviewSyncError):
            frs.run_sync_campaign(
                package_dir,
                generate=lambda _payload: {"response_text": "{}"},
            )

        persisted = fr.load_campaign_package(package_dir)
        self.assertEqual(persisted["units"][0]["status"], fr.STATUS_PENDING)

    def test_provider_request_metadata_is_not_persisted(self) -> None:
        package_dir = self._package_dir()
        build_package(package_dir, count=1)

        def generate(_payload):
            return {
                "response_text": json.dumps({"findings": []}),
                "provider": "fake",
                "model": "test-model",
                "request_metadata": {"Authorization": "Bearer SECRET-TOKEN"},
                "response_payload": {"echo": "SECRET-TOKEN"},
            }

        frs.run_sync_campaign(package_dir, generate=generate)

        package = fr.load_campaign_package(package_dir)
        for key in ("review_units", "findings", "manifest", "report"):
            path = package["paths"].get(key)
            if not path:
                continue
            with open(path, "r", encoding="utf-8") as handle:
                self.assertNotIn("SECRET-TOKEN", handle.read())

    def test_internal_generate_exception_is_not_recorded_as_failure(self) -> None:
        package_dir = self._package_dir()
        build_package(package_dir, count=1)

        def generate(_payload):
            raise TypeError("internal caller bug")

        with self.assertRaises(TypeError):
            frs.run_sync_campaign(package_dir, generate=generate)

        persisted = fr.load_campaign_package(package_dir)
        self.assertEqual(persisted["units"][0]["status"], fr.STATUS_PENDING)

    def test_key_error_from_generate_is_recorded_as_unit_failure(self) -> None:
        package_dir = self._package_dir()
        build_package(package_dir, count=1)

        def generate(_payload):
            raise KeyError("choices")

        result = frs.run_sync_campaign(package_dir, generate=generate)

        self.assertEqual(result["failed_delta"], 1)
        persisted = fr.load_campaign_package(package_dir)
        self.assertEqual(persisted["units"][0]["status"], fr.STATUS_FAILED)
        self.assertTrue(
            str(persisted["units"][0]["error"]).startswith("sync_provider_error")
        )

    def test_batch_package_is_rejected(self) -> None:
        package_dir = self._package_dir()
        build_package(package_dir, count=1, strategy=fr.EXECUTION_STRATEGY_GEMINI_BATCH)

        with self.assertRaises(frs.FinalReviewSyncError):
            frs.run_sync_campaign(
                package_dir,
                generate=lambda _payload: {"response_text": "{}"},
            )


class StatusContractTests(unittest.TestCase):
    def test_sync_package_manifest_records_strategy_and_input_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            package_dir = os.path.join(tmp, "campaign")
            build_package(package_dir, count=1)
            manifest = fr.load_campaign_package(package_dir)["manifest"]
            self.assertEqual(manifest["execution_strategy"], "sync")
            self.assertEqual(manifest["input_jsonl_path"], "")
            self.assertEqual(
                manifest["final_review_settings"]["execution_strategy"],
                "sync",
            )

    def test_status_exposes_execution_strategy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            package_dir = os.path.join(tmp, "campaign")
            build_package(package_dir, count=1)
            status = fr.collect_campaign_status(package_dir)
            self.assertEqual(
                status["execution_strategy"],
                fr.EXECUTION_STRATEGY_SYNC,
            )
            self.assertIn(
                "execution: sync",
                fr.format_status_text(status),
            )


class RunFinalReviewRunSyncCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _sync_section(self) -> tuple[dict, str]:
        section = editor.empty_section()
        section = editor.add_provider(
            section,
            label="OpenAI",
            adapter="openai_compatible",
            provider="openai",
            base_url="https://api.example/v1",
            credential_kind="none",
        )
        provider_id = editor.provider_ids(section)[0]
        section = editor.add_profile(
            section,
            label="Main",
            provider_id=provider_id,
            model="gpt-4.1-mini",
        )
        profile_id = editor.profile_ids(section)[0]
        section = editor.set_defaults(
            section,
            primary_profile_id=profile_id,
            execution_strategy="sync",
        )
        section = editor.set_route(
            section,
            "final_review",
            enabled=True,
            profile_id=profile_id,
            strategy="sync",
        )
        return section, profile_id

    def _package_with_routing(self) -> tuple[str, str]:
        package_dir = os.path.join(self.tmp.name, "campaign")
        build_package(package_dir, count=1)
        section, profile_id = self._sync_section()
        plan = routing_reader.read_routing_plan({"model_routing": section})
        package = fr.load_campaign_package(package_dir)
        manifest = dict(package["manifest"])
        manifest["model_routing"] = plan.to_manifest_dict()
        fr.write_campaign_package(
            package_dir,
            manifest=manifest,
            snapshot=dict(package["snapshot"]),
            units=list(package["units"]),
            findings=list(package["findings"]),
        )
        return package_dir, profile_id

    def test_run_final_review_run_sync_ingests_units(self) -> None:
        package_dir, profile_id = self._package_with_routing()
        context = {
            "context_digest": "live-context",
            "snapshot_digest": "live-snapshot",
            "prompt_context": {},
        }
        with (
            mock.patch.object(
                batch,
                "_collect_final_review_context_snapshot",
                return_value=context,
            ),
            mock.patch.object(
                batch,
                "run_sync_request",
                return_value={
                    "response_text": json.dumps({"findings": []}),
                    "provider": "fake",
                    "model": "gpt-4.1-mini",
                    "usage_metadata": {"total_tokens": 4},
                },
            ),
            mock.patch.object(batch, "remember_latest_manifest"),
        ):
            result = batch.run_final_review_run_sync(package_dir)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["profile_id"], profile_id)
        self.assertEqual(result["done_delta"], 1)
        self.assertEqual(result["execution_strategy"], "sync")
        loaded = fr.load_campaign_package(package_dir)
        self.assertEqual(loaded["units"][0]["status"], fr.STATUS_DONE)

    def test_cli_unknown_confirmation_and_usage_replay_have_stable_identity(self):
        package_dir, _ = self._package_with_routing()
        package = fr.load_campaign_package(package_dir)
        argv = ["final-review-run-sync", package_dir, "--output", "json"]
        response = {
            "response_text": response_for(package["units"][0]), "usage_metadata": {"total_tokens": 3},
            "response_payload": {"responseId": "test-id", "private": "omit"},
        }
        with (
            mock.patch.object(batch.legacy, "TRANSLATOR_CONFIG", str(Path(self.tmp.name) / "empty.json")),
            mock.patch.object(batch.legacy, "load_config"),
            mock.patch.object(batch, "load_batch_settings"),
            mock.patch.object(batch, "_collect_final_review_context_snapshot", return_value=package["snapshot"]),
            mock.patch.object(batch, "run_sync_request", side_effect=[KeyboardInterrupt, response]) as generate,
            mock.patch.object(batch, "remember_latest_manifest"),
            mock.patch.object(batch.legacy, "BASE_DIR", self.tmp.name),
            mock.patch.object(batch.legacy, "load_translator_settings"),
            mock.patch.object(batch.legacy, "load_glossary"),
            mock.patch.object(batch, "record_generation_usage_best_effort",
                              wraps=batch.record_generation_usage_best_effort) as usage,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            with self.assertRaises(KeyboardInterrupt):
                batch.main(argv)
            self.assertNotEqual(batch.main(argv), 0)
            error = json.loads(output.getvalue())["error"]
            self.assertEqual(error["code"], "REVIEW_OUTCOME_UNKNOWN")
            generate.assert_called_once()
            with mock.patch("quality_review.sync_dispatch.PendingDispatch.finish", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    batch.main([*argv, "--retry-unknown", error["details"]["confirmation_token"]])
            self.assertEqual(batch.main(argv), 0)
            self.assertEqual(generate.call_count, 2)
            first, replay = (call.kwargs for call in usage.call_args_list)
            for field in ("source_key", "run_id"):
                self.assertEqual(first[field], replay[field])
            self.assertEqual(first["result"]["usage_metadata"], replay["result"]["usage_metadata"])
            self.assertEqual(first["result"]["response_payload"], {"id": "test-id"})
            self.assertEqual(first["result"]["response_payload"], replay["result"]["response_payload"])
            self.assertEqual(generate.call_args.kwargs["retry_attempts"], 1)
            self.assertEqual(len(batch.model_usage_ledger.UsageLedger(self.tmp.name).load()["records"]), 1)

    def test_run_sync_command_recovers_from_before_ingest(self) -> None:
        package_dir, _ = self._package_with_routing()
        package = fr.load_campaign_package(package_dir)
        response = response_for(package["units"][0], with_finding=True)
        with (
            mock.patch.object(batch, "_collect_final_review_context_snapshot", return_value=package["snapshot"]),
            mock.patch.object(batch, "run_sync_request", return_value={"response_text": response}) as generate,
            mock.patch.object(batch, "remember_latest_manifest"),
            mock.patch.object(batch, "record_generation_usage_best_effort") as usage,
        ):
            with mock.patch.object(fr_llm, "ingest_result_rows", side_effect=OSError("fixture: interrupted")):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    batch.run_final_review_run_sync(package_dir)
            result = batch.run_final_review_run_sync(package_dir)

        self.assertEqual(result["run_count"], 0)
        self.assertEqual(result["finding_count"], 1)
        generate.assert_called_once()
        usage.assert_called_once()

    def test_batch_only_commands_reject_sync_package(self) -> None:
        package_dir, _profile_id = self._package_with_routing()
        manifest_path = fr.load_campaign_package(package_dir)["paths"]["manifest"]

        with self.assertRaises(cli_contract.MachineContractError) as resume_error:
            batch.run_final_review_resume(manifest_path)
        self.assertEqual(resume_error.exception.code_name, "FINAL_REVIEW_USE_RUN_SYNC")

        with self.assertRaises(cli_contract.MachineContractError) as ingest_error:
            batch.run_final_review_ingest_results(manifest_path)
        self.assertEqual(ingest_error.exception.code_name, "FINAL_REVIEW_USE_RUN_SYNC")

    def test_run_sync_rejects_batch_package_with_stable_code(self) -> None:
        package_dir = os.path.join(self.tmp.name, "batch-campaign")
        build_package(package_dir, count=1, strategy=fr.EXECUTION_STRATEGY_GEMINI_BATCH)
        manifest_path = fr.load_campaign_package(package_dir)["paths"]["manifest"]

        with self.assertRaises(cli_contract.MachineContractError) as captured:
            batch.run_final_review_run_sync(manifest_path)

        self.assertEqual(captured.exception.code_name, "FINAL_REVIEW_NOT_SYNC")

    def test_aborted_sync_is_not_retryable_for_systemic_categories(self) -> None:
        package_dir, _profile_id = self._package_with_routing()
        context = {
            "context_digest": "live-context",
            "snapshot_digest": "live-snapshot",
            "prompt_context": {},
        }
        with (
            mock.patch.object(
                batch,
                "_collect_final_review_context_snapshot",
                return_value=context,
            ),
            mock.patch.object(
                batch,
                "run_sync_request",
                side_effect=SyncBackendError("authentication"),
            ),
            mock.patch.object(batch, "remember_latest_manifest"),
            mock.patch.object(batch, "print_banner"),
        ):
            with self.assertRaises(cli_contract.MachineContractError) as captured:
                batch.run_final_review_run_sync(package_dir)

        self.assertEqual(captured.exception.code_name, "FINAL_REVIEW_SYNC_ABORTED")
        self.assertFalse(captured.exception.retryable)

    def test_run_sync_uses_frozen_generation_settings(self) -> None:
        package_dir, _profile_id = self._package_with_routing()
        package = fr.load_campaign_package(package_dir)
        manifest = dict(package["manifest"])
        manifest["settings"] = {
            "temperature": 0.7,
            "max_output_tokens": 123,
            "thinking_level": "LOW",
        }
        manifest["final_review_settings"] = {
            **dict(manifest.get("final_review_settings") or {}),
            "temperature": 0.7,
            "max_output_tokens": 123,
            "thinking_level": "LOW",
        }
        fr.write_campaign_package(
            package_dir,
            manifest=manifest,
            snapshot=dict(package["snapshot"]),
            units=list(package["units"]),
            findings=list(package["findings"]),
        )
        context = {
            "context_digest": "live-context",
            "snapshot_digest": "live-snapshot",
            "prompt_context": {},
        }
        captured: dict = {}

        def fake_run_sync(payload, route, plan=None):
            captured["config"] = dict(payload["generation_config"])
            return {
                "response_text": json.dumps({"findings": []}),
                "provider": "fake",
                "model": "gpt-4.1-mini",
            }

        with (
            mock.patch.object(
                batch,
                "_collect_final_review_context_snapshot",
                return_value=context,
            ),
            mock.patch.object(
                batch,
                "run_sync_request",
                side_effect=fake_run_sync,
            ),
            mock.patch.object(batch, "remember_latest_manifest"),
        ):
            batch.run_final_review_run_sync(package_dir)

        self.assertEqual(captured["config"]["temperature"], 0.7)
        self.assertEqual(captured["config"]["max_output_tokens"], 123)

    def test_usage_recording_never_receives_request_metadata(self) -> None:
        package_dir, _profile_id = self._package_with_routing()
        context = {
            "context_digest": "live-context",
            "snapshot_digest": "live-snapshot",
            "prompt_context": {},
        }
        with (
            mock.patch.object(
                batch,
                "_collect_final_review_context_snapshot",
                return_value=context,
            ),
            mock.patch.object(
                batch,
                "run_sync_request",
                return_value={
                    "response_text": json.dumps({"findings": []}),
                    "provider": "fake",
                    "model": "gpt-4.1-mini",
                    "usage_metadata": {"total_tokens": 4},
                    "request_metadata": {
                        "Authorization": "Bearer SECRET-TOKEN",
                    },
                },
            ),
            mock.patch.object(batch, "remember_latest_manifest"),
            mock.patch.object(
                batch,
                "record_generation_usage_best_effort",
            ) as usage_recorder,
        ):
            batch.run_final_review_run_sync(package_dir)

        usage_recorder.assert_called_once()
        passed = usage_recorder.call_args.kwargs["result"]
        serialized = json.dumps(passed, ensure_ascii=False)
        self.assertNotIn("SECRET-TOKEN", serialized)
        self.assertNotIn("request_metadata", passed)

    def test_sync_campaign_missing_frozen_plan_is_rejected(self) -> None:
        package_dir, _profile_id = self._package_with_routing()
        package = fr.load_campaign_package(package_dir)
        manifest = dict(package["manifest"])
        manifest.pop("model_routing", None)
        fr.write_campaign_package(
            package_dir,
            manifest=manifest,
            snapshot=dict(package["snapshot"]),
            units=list(package["units"]),
            findings=list(package["findings"]),
        )

        with self.assertRaises(cli_contract.MachineContractError) as captured:
            batch.run_final_review_run_sync(package_dir)

        self.assertEqual(
            captured.exception.code_name,
            "FINAL_REVIEW_PLAN_MISSING",
        )

    def test_negative_limit_returns_stable_usage_error(self) -> None:
        package_dir, _profile_id = self._package_with_routing()

        with self.assertRaises(cli_contract.MachineContractError) as captured:
            batch.run_final_review_run_sync(package_dir, limit=-1)

        self.assertEqual(
            captured.exception.code_name,
            "FINAL_REVIEW_LIMIT_INVALID",
        )
        self.assertEqual(
            captured.exception.semantic_exit_code,
            cli_contract.EXIT_USAGE,
        )

    def test_fail_fast_abort_is_retryable_with_rerun_action(self) -> None:
        package_dir, _profile_id = self._package_with_routing()
        context = {
            "context_digest": "live-context",
            "snapshot_digest": "live-snapshot",
            "prompt_context": {},
        }
        with (
            mock.patch.object(
                batch,
                "_collect_final_review_context_snapshot",
                return_value=context,
            ),
            mock.patch.object(
                batch,
                "run_sync_request",
                side_effect=SyncBackendError("provider_error"),
            ),
            mock.patch.object(batch, "remember_latest_manifest"),
        ):
            with self.assertRaises(cli_contract.MachineContractError) as captured:
                batch.run_final_review_run_sync(package_dir, fail_fast=True)

        self.assertEqual(captured.exception.code_name, "FINAL_REVIEW_SYNC_ABORTED")
        self.assertTrue(captured.exception.retryable)
        self.assertEqual(
            captured.exception.suggested_action,
            "rerun_final_review_run_sync",
        )
        self.assertIn("fail-fast", str(captured.exception))

    def test_machine_envelope_exposes_sync_result_fields(self) -> None:
        result = {
            "status": "completed",
            "package_dir": "C:/tmp/review",
            "manifest_path": "C:/tmp/review/manifest.json",
            "execution_strategy": "sync",
            "profile_id": "openai-sync",
            "provider": "openai",
            "model": "gpt-4.1-mini",
            "run_count": 2,
            "skip_count": 1,
            "deferred_count": 0,
            "done_delta": 2,
            "failed_delta": 0,
            "finding_count": 3,
            "to_run_unit_ids": ["u1", "u2"],
            "dry_run": False,
            "limit": 0,
            "campaign_status": {"status": "done"},
        }
        envelope = batch.build_machine_success_envelope(
            "final-review-run-sync",
            result,
            mock.Mock(),
        )

        self.assertTrue(envelope["ok"])
        self.assertEqual(envelope["status"], "completed")
        payload = envelope["result"]
        self.assertEqual(payload["execution_strategy"], "sync")
        self.assertEqual(payload["profile_id"], "openai-sync")
        self.assertEqual(payload["run_count"], 2)
        self.assertEqual(payload["skip_count"], 1)
        self.assertEqual(payload["done_delta"], 2)
        self.assertEqual(payload["finding_count"], 3)
        self.assertEqual(payload["campaign_status"], {"status": "done"})

    def test_route_profile_without_strategy_keeps_batch_behavior(self) -> None:
        section = editor.empty_section()
        section = editor.add_provider(
            section,
            label="Gemini",
            adapter="gemini",
            provider="gemini",
            credential_kind="api_keys_json",
            credential_name="api_keys",
        )
        provider_id = editor.provider_ids(section)[0]
        section = editor.add_profile(
            section,
            label="Gemini Batch",
            provider_id=provider_id,
            model="gemini-3.5-flash",
        )
        profile_id = editor.profile_ids(section)[0]
        section = editor.set_defaults(
            section,
            primary_profile_id=profile_id,
            execution_strategy="gemini_batch",
        )
        section["legacy_entrypoints"] = {"batch_profile_id": profile_id}
        section["routes"] = {
            "project_analysis": {"profile_id": profile_id, "strategy": "sync"},
            "final_review": {"profile_id": profile_id},
        }

        with runtime.runtime_config_scope(
            runtime.RuntimeConfig(model_routing_config=section)
        ):
            plan = batch.freeze_final_review_routing_plan()

        self.assertEqual(plan.routes["final_review"].strategy.value, "gemini_batch")
        self.assertEqual(plan.routes["final_review"].profile_id, profile_id)

    def test_missing_final_review_route_does_not_follow_sync_default(self) -> None:
        section, _profile_id = self._sync_section()
        section = editor.set_route(section, "final_review", enabled=False)
        self.assertNotIn("final_review", section.get("routes", {}))

        with runtime.runtime_config_scope(
            runtime.RuntimeConfig(model_routing_config=section)
        ):
            with self.assertRaises(cli_contract.MachineContractError):
                batch.freeze_final_review_routing_plan()

    def test_freeze_final_review_plan_accepts_v1_sync_without_legacy_entrypoints(self) -> None:
        section, _profile_id = self._sync_section()
        self.assertNotIn("legacy_entrypoints", section)

        with runtime.runtime_config_scope(
            runtime.RuntimeConfig(model_routing_config=section)
        ):
            plan = batch.freeze_final_review_routing_plan()

        self.assertEqual(plan.routes["final_review"].strategy.value, "sync")

    def test_run_sync_request_direct_adapter_skips_gemini_client(self) -> None:
        section, _profile_id = self._sync_section()
        plan = routing_reader.read_routing_plan({"model_routing": section})
        route = plan.routes["final_review"]

        class FakeBackend:
            def generate(self, request):
                return SyncGenerationResult(
                    provider="openai",
                    model=request.model,
                    execution_mode="sync",
                    response_payload={"ok": True},
                    response_text='{"findings": []}',
                )

        with (
            mock.patch.object(
                batch.model_profile,
                "build_sync_backend",
                return_value=FakeBackend(),
            ) as factory,
            mock.patch.object(
                batch,
                "create_batch_client",
                side_effect=AssertionError("direct adapter must not create a Gemini client"),
            ),
        ):
            raw = batch.run_sync_request(
                {"contents": "review this", "generation_config": {}},
                route,
                plan=plan,
            )

        self.assertEqual(raw["response_text"], '{"findings": []}')
        self.assertEqual(raw["provider"], "openai")
        factory.assert_called_once()
        self.assertNotIn("custom_providers", factory.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()
