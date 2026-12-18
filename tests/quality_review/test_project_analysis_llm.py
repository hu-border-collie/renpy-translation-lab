# -*- coding: utf-8 -*-
"""Offline tests for Project Analysis LLM map-reduce (#254 PR B)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from quality_review import project_analysis as pa
from quality_review.sync_dispatch import ReviewRecoveryError
from quality_review import project_analysis_generate as gen
from quality_review import project_analysis_llm as llm
from providers.sync_model_backend import SyncGenerationRequest, SyncGenerationResult, SYNC_EXECUTION_MODE

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "project_analysis_routes_minimal"
SCRIPT = FIXTURE_DIR / "script.rpy"
KEYWORDS = FIXTURE_DIR / "keyword_chunk_summaries.jsonl"


class FakeBackend:
    provider = "fake"

    def __init__(self) -> None:
        self.calls: list[SyncGenerationRequest] = []

    def generate(self, request: SyncGenerationRequest) -> SyncGenerationResult:
        self.calls.append(request)
        system = str((request.config or {}).get("system_instruction") or "")
        user = ""
        contents = request.contents or []
        if contents and isinstance(contents[0], dict):
            parts = contents[0].get("parts") or []
            if parts and isinstance(parts[0], dict):
                user = str(parts[0].get("text") or "")
        if "Label id:" in user:
            text = "LLM-LABEL: refined label summary for testing."
        elif "Route id:" in user:
            text = "LLM-ROUTE: refined route summary for testing."
        else:
            text = "# LLM Brief\n\nRefined project brief for testing."
        return SyncGenerationResult(
            provider=self.provider,
            model=request.model,
            execution_mode=SYNC_EXECUTION_MODE,
            response_payload={"text": text},
            response_text=text,
            usage_metadata={
                "prompt_token_count": 10,
                "candidates_token_count": 4,
                "total_token_count": 14,
            },
        )


class MapReduceTests(unittest.TestCase):
    def test_resumes_saved_response_after_process_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = os.path.join(tmp, "pa")
            gen.ingest_keyword_summaries(str(KEYWORDS), store_dir=store_dir)
            gen.build_structure_drafts(
                store_dir=store_dir,
                base_dir=str(FIXTURE_DIR),
                script_roots=[str(FIXTURE_DIR)],
                entry_labels=["start"],
            )
            store = pa.ProjectAnalysisStore(store_dir)
            labels = store.load_summaries(pa.KIND_LABEL)
            routes = store.load_routes()
            manifest = store.load_manifest()
            child = subprocess.run(
                [sys.executable, "-B", "-c", """
import os
import sys
from tests.quality_review.test_project_analysis_llm import FakeBackend, llm

class InterruptedBackend(FakeBackend):
    def generate(self, request):
        if self.calls:
            os._exit(76)
        return super().generate(request)

llm.run_mapreduce_drafts(store_dir=sys.argv[1], backend=InterruptedBackend(),
                         config={"model": "fake-model"})
""", store_dir],
                cwd=Path(__file__).resolve().parents[2],
                capture_output=True,
                timeout=25,
            )
            self.assertEqual(child.returncode, 76, child.stderr.decode(errors="replace"))
            self.assertEqual(store.load_summaries(pa.KIND_LABEL), labels)
            self.assertEqual(store.load_routes(), routes)
            self.assertEqual(store.load_manifest(), manifest)
            backend = FakeBackend()
            options = dict(store_dir=store_dir, backend=backend, config={"model": "fake-model"})
            with self.assertRaisesRegex(ReviewRecoveryError, "outcome unknown") as caught:
                llm.run_mapreduce_drafts(**options)
            token = caught.exception.confirmation_token
            for flags in ({"force": True}, {"retry_token": "0" * 64},
                          {"retry_token": token, "routing_identity": "other"}):
                with self.assertRaises(ReviewRecoveryError):
                    llm.run_mapreduce_drafts(**options, **flags)
            self.assertEqual(backend.calls, [])
            retry = llm.run_mapreduce_drafts(**options, retry_token=token, pricing={"input_per_million": 1})
            self.assertGreater(retry["usage"]["estimated_cost"], 0)
            self.assertEqual(retry["status"], "retry_saved")
            self.assertEqual(len(backend.calls), 1)
            self.assertEqual(store.load_manifest(), manifest)
            with self.assertRaises(ReviewRecoveryError):
                llm.run_mapreduce_drafts(**options, retry_token=token)
            usage = []
            result = llm.run_mapreduce_drafts(**options, usage_recorder=usage.append)
            self.assertEqual(result["resumed_responses"], 2)
            self.assertEqual(result["usage"]["requests"], len(backend.calls) - 1)
            self.assertEqual(len(usage), len(backend.calls) + 1)
            self.assertTrue(usage[0]["resumed"])
            self.assertEqual(result["labels_refined"], len(labels))
            self.assertEqual(result["routes_refined"], len(routes))
            self.assertTrue(result["brief_refined"])

    def test_analysis_confirmation_rotates_and_receipt_wins_over_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            gen.build_structure_drafts(
                store_dir=tmp, base_dir=str(FIXTURE_DIR),
                script_roots=[str(FIXTURE_DIR)], entry_labels=["start"],
            )
            options = dict(store_dir=tmp, config={"model": "fake-model"}, provider="fake")
            interrupted = mock.Mock(side_effect=KeyboardInterrupt)
            token = ""
            for _ in range(2):
                with self.assertRaises(KeyboardInterrupt):
                    llm.run_mapreduce_drafts(**options, generate=interrupted, retry_token=token)
                with self.assertRaises(ReviewRecoveryError):
                    llm.run_mapreduce_drafts(**options, generate=interrupted, retry_token=token)
                with self.assertRaises(ReviewRecoveryError) as current:
                    llm.run_mapreduce_drafts(**options, generate=interrupted)
                self.assertNotEqual(current.exception.confirmation_token, token)
                token = current.exception.confirmation_token
            self.assertEqual(interrupted.call_count, 2)
            backend = FakeBackend()
            with mock.patch("quality_review.sync_dispatch.PendingDispatch.finish", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    llm.run_mapreduce_drafts(**options, backend=backend, retry_token=token)
            result = llm.run_mapreduce_drafts(**options, backend=backend)
            self.assertEqual(result["resumed_responses"], 1)
            self.assertNotIn(backend.calls[0], backend.calls[1:])

    def test_interrupted_empty_receipt_is_known_but_not_a_draft(self):
        with tempfile.TemporaryDirectory() as tmp:
            gen.build_structure_drafts(
                store_dir=tmp, base_dir=str(FIXTURE_DIR),
                script_roots=[str(FIXTURE_DIR)], entry_labels=["start"],
            )
            generate = mock.Mock(return_value=SyncGenerationResult("fake", "model", SYNC_EXECUTION_MODE, {}))
            options = dict(store_dir=tmp, generate=generate, config={"model": "model"})
            with mock.patch("quality_review.sync_dispatch.PendingDispatch.finish", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    llm.run_mapreduce_drafts(**options)
            with self.assertRaises(llm.ProjectAnalysisResponseError):
                llm.run_mapreduce_drafts(**options)
            generate.assert_called_once()
            self.assertEqual(pa.ProjectAnalysisStore(tmp).load_brief_text(published=True), "")

    def test_resumes_prepared_drafts_after_local_write_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = os.path.join(tmp, "pa")
            gen.build_structure_drafts(
                store_dir=store_dir, base_dir=str(FIXTURE_DIR),
                script_roots=[str(FIXTURE_DIR)], entry_labels=["start"],
            )
            backend = FakeBackend()
            store = pa.ProjectAnalysisStore(store_dir)
            with mock.patch.object(store.__class__, "save_routes", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    llm.run_mapreduce_drafts(
                        store_dir=store_dir, backend=backend, config={"model": "fake-model"},
                        force=True,
                    )
            self.assertGreater(len(backend.calls), 1)
            self.assertEqual(store.load_brief_text(published=True), "")
            resumed_backend = FakeBackend()
            result = llm.run_mapreduce_drafts(
                store_dir=store_dir, backend=resumed_backend, config={"model": "fake-model"},
            )
            self.assertEqual(resumed_backend.calls, [])
            self.assertEqual(result["usage"]["requests"], 0)
            self.assertEqual(result["resumed_responses"], len(backend.calls))
            self.assertIn("LLM Brief", store.load_brief_text(published=False))
            self.assertEqual(store.load_brief_text(published=True), "")

    def test_changed_route_never_reuses_saved_responses(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = os.path.join(tmp, "pa")
            gen.build_structure_drafts(
                store_dir=store_dir, base_dir=str(FIXTURE_DIR),
                script_roots=[str(FIXTURE_DIR)], entry_labels=["start"],
            )
            stopped = FakeBackend()

            def generate(request):
                if stopped.calls:
                    raise KeyboardInterrupt
                return stopped.generate(request)

            with self.assertRaises(KeyboardInterrupt):
                llm.run_mapreduce_drafts(
                    store_dir=store_dir, generate=generate, config={"model": "fake-model"},
                    routing_identity="route-one",
                )
            restarted = FakeBackend()
            result = llm.run_mapreduce_drafts(
                store_dir=store_dir, generate=restarted.generate, config={"model": "fake-model"},
                routing_identity="route-two",
            )
            self.assertEqual(result["resumed_responses"], 0)
            self.assertEqual(stopped.calls[0], restarted.calls[0])

    def test_response_checkpoint_failure_stops_further_requests(self):
        from foundation.atomic_io import atomic_write_json

        with tempfile.TemporaryDirectory() as tmp:
            store_dir = os.path.join(tmp, "pa")
            gen.build_structure_drafts(
                store_dir=store_dir, base_dir=str(FIXTURE_DIR),
                script_roots=[str(FIXTURE_DIR)], entry_labels=["start"],
            )
            store = pa.ProjectAnalysisStore(store_dir)
            original_manifest = store.load_manifest()
            backend = FakeBackend()

            def write(path, envelope):
                if "result" in envelope["payload"]:
                    raise OSError("checkpoint unavailable")
                return atomic_write_json(path, envelope)

            with mock.patch("quality_review.project_analysis_checkpoint.atomic_write_json", side_effect=write):
                with self.assertRaisesRegex(pa.ProjectAnalysisError, "checkpoint. Generation stopped"):
                    llm.run_mapreduce_drafts(
                        store_dir=store_dir, backend=backend, config={"model": "fake-model"},
                    )
            self.assertEqual(len(backend.calls), 1)
            self.assertEqual(store.load_manifest(), original_manifest)

    def test_new_gemini_model_omits_sampling_from_analysis_request(self):
        request = llm._build_request(
            model="gemini-3.5-flash",
            system="system",
            user="user",
        )
        self.assertNotIn("temperature", request.config)
        self.assertEqual(request.config["max_output_tokens"], 2048)
        self.assertEqual(
            request.config["timeout"],
            llm.DEFAULT_SYNC_TIMEOUT_SECONDS,
        )

    def test_analysis_request_uses_configured_sync_timeout(self):
        request = llm._build_request(
            model="fake-model",
            system="system",
            user="user",
            timeout_seconds=45,
        )
        self.assertEqual(request.config["timeout"], 45)

    def test_empty_reasoning_exhausted_response_has_stable_reason_code(self):
        def generate(_request):
            return SyncGenerationResult(
                provider="fake",
                model="fake-model",
                execution_mode=SYNC_EXECUTION_MODE,
                response_payload={},
                response_text="",
                finish_reason="length",
                usage_metadata={
                    "completion_tokens": 64,
                    "completion_tokens_details": {
                        "reasoning_tokens": 64,
                        "text_tokens": 0,
                    },
                },
            )

        with self.assertRaises(llm.ProjectAnalysisResponseError) as captured:
            llm.complete_analysis_text(
                generate,
                model="fake-model",
                system="system",
                user="user",
                max_output_tokens=64,
            )

        self.assertEqual(captured.exception.category, "invalid_response")
        self.assertEqual(
            captured.exception.reason_code,
            "reasoning_budget_exhausted",
        )

    def test_mapreduce_refines_labels_routes_brief(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = os.path.join(tmp, "pa")
            gen.ingest_keyword_summaries(str(KEYWORDS), store_dir=store_dir)
            gen.build_structure_drafts(
                store_dir=store_dir,
                base_dir=str(FIXTURE_DIR),
                script_roots=[str(FIXTURE_DIR)],
                entry_labels=["start"],
            )
            backend = FakeBackend()
            usage_events = []
            result = llm.run_mapreduce_drafts(
                store_dir=store_dir,
                backend=backend,
                config={"model": "fake-model"},
                force=True,
                usage_recorder=usage_events.append,
            )
            self.assertGreaterEqual(result["labels_refined"], 1)
            self.assertGreaterEqual(result["routes_refined"], 1)
            self.assertGreater(len(backend.calls), 0)
            self.assertEqual(result["prompt_schema_version"], llm.PROMPT_SCHEMA_VERSION)
            self.assertEqual(len(usage_events), len(backend.calls))
            self.assertTrue({"label", "route", "brief"}.issubset(
                {event["stage"] for event in usage_events}
            ))
            self.assertTrue(all("result" in event for event in usage_events))

            store = pa.ProjectAnalysisStore(store_dir)
            labels = store.load_summaries(pa.KIND_LABEL)
            self.assertTrue(any("LLM-LABEL" in (r.get("summary") or "") for r in labels))
            routes = store.load_routes()
            self.assertTrue(any("LLM-ROUTE" in (r.get("summary") or "") for r in routes))
            brief = store.load_brief_text(published=False)
            self.assertIn("LLM Brief", brief)
            # Evidence IDs preserved on at least one refined label when present.
            with_ids = [r for r in labels if r.get("evidence_item_ids")]
            self.assertTrue(with_ids)

    def test_usage_recorder_failure_does_not_abort_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = os.path.join(tmp, "pa")
            gen.ingest_keyword_summaries(str(KEYWORDS), store_dir=store_dir)
            gen.build_structure_drafts(
                store_dir=store_dir,
                base_dir=str(FIXTURE_DIR),
                script_roots=[str(FIXTURE_DIR)],
                entry_labels=["start"],
            )
            backend = FakeBackend()

            def boom(_event):
                raise RuntimeError("ledger unavailable")

            result = llm.run_mapreduce_drafts(
                store_dir=store_dir,
                backend=backend,
                config={"model": "fake-model"},
                force=True,
                usage_recorder=boom,
            )
            self.assertGreaterEqual(result["labels_refined"], 1)
            self.assertGreaterEqual(result["routes_refined"], 1)
            self.assertGreater(len(backend.calls), 0)

    def test_usage_summary_derives_reasoning_diagnostics_from_bare_backend(self):
        class ReasoningBackend(FakeBackend):
            def generate(self, request):
                base = super().generate(request)
                return SyncGenerationResult(
                    provider=base.provider,
                    model=base.model,
                    execution_mode=base.execution_mode,
                    response_payload=base.response_payload,
                    response_text=base.response_text,
                    finish_reason="length",
                    usage_metadata={
                        "prompt_tokens": 10,
                        "completion_tokens": 8,
                        "total_tokens": 18,
                        "completion_tokens_details": {
                            "reasoning_tokens": 6,
                            "text_tokens": 2,
                        },
                    },
                )

        with tempfile.TemporaryDirectory() as tmp:
            store_dir = os.path.join(tmp, "pa")
            gen.ingest_keyword_summaries(str(KEYWORDS), store_dir=store_dir)
            gen.build_structure_drafts(
                store_dir=store_dir,
                base_dir=str(FIXTURE_DIR),
                script_roots=[str(FIXTURE_DIR)],
                entry_labels=["start"],
            )
            events = []
            result = llm.run_mapreduce_drafts(
                store_dir=store_dir,
                backend=ReasoningBackend(),
                config={"model": "fake-model", "max_output_tokens": 8},
                force=True,
                usage_recorder=events.append,
            )

        self.assertEqual(
            result["usage"]["reasoning_budget_pressure_count"],
            result["usage"]["requests"],
        )
        self.assertEqual(result["usage"]["truncated_output_count"], result["usage"]["requests"])
        self.assertTrue(
            all(
                event["output_diagnostics"]["reasoning_budget_pressure"]
                for event in events
            )
        )

    def test_optional_inputs_are_prompted_persisted_and_invalidate_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = os.path.join(tmp, "pa")
            gen.ingest_keyword_summaries(str(KEYWORDS), store_dir=store_dir)
            gen.build_structure_drafts(
                store_dir=store_dir,
                base_dir=str(FIXTURE_DIR),
                script_roots=[str(FIXTURE_DIR)],
                entry_labels=["start"],
            )
            backend = FakeBackend()
            inputs = {
                "macro_setting": {
                    "content": "Tone: restrained",
                    "provenance": {"kind": "macro_setting", "artifact": "batch.macro_setting"},
                }
            }
            first = llm.run_mapreduce_drafts(
                store_dir=store_dir,
                backend=backend,
                config={"model": "fake-model"},
                provider="fake",
                analysis_inputs=inputs,
            )
            self.assertGreater(first["labels_refined"], 0)
            self.assertTrue(
                any(
                    "Optional project context" in str(request.contents)
                    and "Tone: restrained" in str(request.contents)
                    for request in backend.calls
                )
            )
            manifest = pa.ProjectAnalysisStore(store_dir).load_manifest()
            generation = manifest["generation"]
            self.assertIn("macro_setting", generation["analysis_inputs"])
            self.assertTrue(generation["analysis_inputs_digest"])
            self.assertNotIn("content", generation["analysis_inputs"]["macro_setting"])

            calls_after_first = len(backend.calls)
            second = llm.run_mapreduce_drafts(
                store_dir=store_dir,
                backend=backend,
                config={"model": "fake-model"},
                provider="fake",
                analysis_inputs=inputs,
            )
            self.assertEqual(second["labels_refined"], 0)
            self.assertEqual(len(backend.calls), calls_after_first)

            changed_inputs = {
                "macro_setting": {
                    "content": "Tone: playful",
                    "provenance": {"kind": "macro_setting", "artifact": "batch.macro_setting"},
                }
            }
            refreshed = llm.run_mapreduce_drafts(
                store_dir=store_dir,
                backend=backend,
                config={"model": "fake-model"},
                provider="fake",
                analysis_inputs=changed_inputs,
            )
            self.assertGreater(refreshed["labels_refined"], 0)
            self.assertGreater(len(backend.calls), calls_after_first)

    def test_skip_when_already_refined(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = os.path.join(tmp, "pa")
            gen.ingest_keyword_summaries(str(KEYWORDS), store_dir=store_dir)
            gen.build_structure_drafts(
                store_dir=store_dir,
                base_dir=str(FIXTURE_DIR),
                script_roots=[str(FIXTURE_DIR)],
                entry_labels=["start"],
            )
            backend = FakeBackend()
            first = llm.run_mapreduce_drafts(
                store_dir=store_dir,
                backend=backend,
                config={"model": "fake-model"},
                force=True,
                provider="fake",
            )
            calls_after_first = len(backend.calls)
            second = llm.run_mapreduce_drafts(
                store_dir=store_dir,
                backend=backend,
                config={"model": "fake-model"},
                force=False,
                provider="fake",
            )
            self.assertGreaterEqual(first["labels_refined"], 1)
            self.assertEqual(second["labels_refined"], 0)
            self.assertGreaterEqual(second["labels_skipped"], 1)
            self.assertFalse(second.get("brief_refined", True))
            # Full no-op: labels, routes, and brief all skip LLM.
            self.assertEqual(len(backend.calls), calls_after_first)

    def test_model_switch_invalidates_label_route_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = os.path.join(tmp, "pa")
            gen.ingest_keyword_summaries(str(KEYWORDS), store_dir=store_dir)
            gen.build_structure_drafts(
                store_dir=store_dir,
                base_dir=str(FIXTURE_DIR),
                script_roots=[str(FIXTURE_DIR)],
                entry_labels=["start"],
            )
            backend = FakeBackend()
            llm.run_mapreduce_drafts(
                store_dir=store_dir,
                backend=backend,
                config={"model": "model-a", "thinking_level": ""},
                force=True,
                provider="fake",
                model="model-a",
            )
            calls_mid = len(backend.calls)
            result = llm.run_mapreduce_drafts(
                store_dir=store_dir,
                backend=backend,
                config={"model": "model-b", "thinking_level": "high"},
                force=False,
                provider="fake",
                model="model-b",
            )
            self.assertGreaterEqual(result["labels_refined"], 1)
            self.assertGreater(len(backend.calls), calls_mid)
            store = pa.ProjectAnalysisStore(store_dir)
            labels = store.load_summaries(pa.KIND_LABEL)
            self.assertTrue(
                any(
                    (r.get("lineage") or {}).get("model") == "model-b"
                    for r in labels
                )
            )

    def test_structure_rebuild_preserves_unaffected_llm_summaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = os.path.join(tmp, "pa")
            gen.ingest_keyword_summaries(str(KEYWORDS), store_dir=store_dir)
            gen.build_structure_drafts(
                store_dir=store_dir,
                base_dir=str(FIXTURE_DIR),
                script_roots=[str(FIXTURE_DIR)],
                entry_labels=["start"],
            )
            backend = FakeBackend()
            llm.run_mapreduce_drafts(
                store_dir=store_dir,
                backend=backend,
                config={"model": "fake-model"},
                force=True,
                provider="fake",
            )
            store = pa.ProjectAnalysisStore(store_dir)
            before = {r["id"]: r.get("summary") for r in store.load_summaries(pa.KIND_LABEL)}
            # Rebuild structure without script content change → preserve LLM text.
            stats = gen.build_structure_drafts(
                store_dir=store_dir,
                base_dir=str(FIXTURE_DIR),
                script_roots=[str(FIXTURE_DIR)],
                entry_labels=["start"],
            )
            self.assertGreaterEqual(stats["label_merge"]["preserved"], 1)
            after = {r["id"]: r.get("summary") for r in store.load_summaries(pa.KIND_LABEL)}
            for lid, summary in before.items():
                if summary and "LLM-LABEL" in str(summary):
                    self.assertEqual(after.get(lid), summary)

    def test_usage_progress_and_cost_are_persisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = os.path.join(tmp, "pa")
            gen.ingest_keyword_summaries(str(KEYWORDS), store_dir=store_dir)
            gen.build_structure_drafts(
                store_dir=store_dir,
                base_dir=str(FIXTURE_DIR),
                script_roots=[str(FIXTURE_DIR)],
                entry_labels=["start"],
            )
            backend = FakeBackend()
            events = []
            result = llm.run_mapreduce_drafts(
                store_dir=store_dir,
                backend=backend,
                config={"model": "fake-model"},
                force=True,
                provider="fake",
                progress=events.append,
                pricing={
                    "currency": "USD",
                    "input_per_million": 1.0,
                    "output_per_million": 2.0,
                },
            )

            self.assertEqual(result["usage"]["requests"], len(backend.calls))
            self.assertEqual(result["usage"]["total_tokens"], len(backend.calls) * 14)
            self.assertGreater(result["usage"]["estimated_cost"], 0)
            self.assertEqual(events[-1]["stage"], "complete")
            self.assertEqual(events[-1]["usage"], result["usage"])
            self.assertEqual(events[-1]["usage"]["currency"], "USD")
            store = pa.ProjectAnalysisStore(store_dir)
            manifest = store.load_manifest()
            self.assertEqual(
                manifest["generation"]["usage"]["requests"], len(backend.calls)
            )
            generation = manifest["generation"]
            store.rebuild_manifest()
            self.assertEqual(store.load_manifest()["generation"], generation)

    def test_script_edit_regenerates_only_affected_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp) / "scripts"
            scripts.mkdir()
            script = scripts / "script.rpy"
            script.write_text(SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
            store_dir = os.path.join(tmp, "pa")
            gen.build_structure_drafts(
                store_dir=store_dir,
                base_dir=tmp,
                script_roots=[str(scripts)],
                entry_labels=["start"],
            )
            backend = FakeBackend()
            llm.run_mapreduce_drafts(
                store_dir=store_dir,
                backend=backend,
                config={"model": "fake-model"},
                force=True,
                provider="fake",
            )
            script.write_text(
                script.read_text(encoding="utf-8").replace(
                    'label path_a:\n', 'label path_a:\n    "local edit"\n'
                ),
                encoding="utf-8",
            )
            rebuilt = gen.build_structure_drafts(
                store_dir=store_dir,
                base_dir=tmp,
                script_roots=[str(scripts)],
                entry_labels=["start"],
            )
            result = llm.run_mapreduce_drafts(
                store_dir=store_dir,
                backend=backend,
                config={"model": "fake-model"},
                force=False,
                provider="fake",
            )

            self.assertGreater(rebuilt["label_merge"]["preserved"], 0)
            self.assertGreater(result["labels_refined"], 0)
            self.assertGreater(result["labels_skipped"], 0)
            self.assertGreater(result["routes_skipped"], 0)

    def test_missing_project_fingerprint_requires_structure_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = os.path.join(tmp, "pa")
            gen.build_structure_drafts(
                store_dir=store_dir,
                base_dir=str(FIXTURE_DIR),
                script_roots=[str(FIXTURE_DIR)],
                entry_labels=["start"],
            )
            store = pa.ProjectAnalysisStore(store_dir)
            manifest = store.load_manifest()
            manifest["artifacts"][pa.KIND_PROJECT_BRIEF]["lineage"] = pa.empty_lineage()
            store.save_manifest(manifest)
            backend = FakeBackend()

            with self.assertRaisesRegex(
                pa.ProjectAnalysisError, "rerun project-analysis-build-structure"
            ):
                llm.run_mapreduce_drafts(
                    store_dir=store_dir,
                    backend=backend,
                    config={"model": "fake-model"},
                )

            self.assertEqual(backend.calls, [])

    def test_requires_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(pa.ProjectAnalysisError):
                llm.run_mapreduce_drafts(
                    store_dir=tmp,
                    backend=FakeBackend(),
                    config={"model": "fake-model"},
                )


if __name__ == "__main__":
    unittest.main()
