"""Durable Sync GUI page and MainWindow wiring tests (#348 P3)."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from foundation import cli_contract

try:
    from PySide6.QtWidgets import QApplication

    from gui_qt.app import MainWindow
    from gui_qt.workflows.sync_translation_workflow import SyncTranslationWorkflow
    from gui_qt.workbench import WorkbenchPageActions
    from gui_qt.work_modes import WorkMode
except ImportError as exc:
    MainWindow = None  # type: ignore[assignment,misc]
    QApplication = None  # type: ignore[assignment,misc]
    SyncTranslationWorkflow = None  # type: ignore[assignment,misc]
    WorkbenchPageActions = None  # type: ignore[assignment,misc]
    WorkMode = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

from tests.support import gui_test_support

RUN_ID = "sync-run-v1-20260910T120000Z"


def snapshot(
    *,
    status: str = "running",
    next_action: str = "resume",
    unknown: int = 0,
) -> dict:
    return {
        "run_id": RUN_ID,
        "run_status": status,
        "revision": 2,
        "plan": {"plan_id": "plan-1", "plan_fingerprint": "abc"},
        "cancellation": {"requested": False},
        "progress": {
            "requests": {
                "total": 4,
                "pending": 1,
                "in_flight": 0,
                "succeeded": 3,
                "retryable_failed": 0,
                "terminal_failed": 0,
                "superseded": 0,
                "outcome_unknown": unknown,
                "cancelled": 0,
            },
            "items": {"expected": 10, "accepted": 9, "unresolved": 1},
            "attempts": {"total": 4, "unknown": 0, "late_ignored": 0},
            "usage": {"known_calls": 4, "total_tokens": 800},
        },
        "next_action": next_action,
    }


def envelope(
    command: str,
    *,
    status: str = "completed",
    result: dict | None = None,
    artifacts: dict | None = None,
) -> str:
    return json.dumps(
        cli_contract.success_envelope(
            command,
            status=status,
            result=result or {},
            artifacts=artifacts or {},
        ),
        ensure_ascii=False,
    )


class _FakeRunner:
    def __init__(self) -> None:
        self.calls: list[tuple[Path, list[str]]] = []
        self.kill_calls = 0
        self.stop_requested = False

    def run(self, script, args) -> bool:
        self.calls.append((Path(script), list(args)))
        return True

    def kill(self) -> None:
        self.kill_calls += 1


@gui_test_support.skip_unless_gui(MainWindow is None, IMPORT_ERROR)
class DurableSyncPageWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        app = QApplication.instance()
        if app is None:
            cls._app = QApplication([])
        else:
            cls._app = app

    def setUp(self) -> None:
        self.window = MainWindow()
        self.window._set_work_mode(
            WorkMode.SYNC_TRANSLATION,
            refresh_manifest_writeback=False,
        )
        self.page = self.window.sync_translation_page

    def tearDown(self) -> None:
        gui_test_support.close_main_window(self.window)
        self.window.deleteLater()

    def test_resume_and_cancel_buttons_use_their_callbacks(self) -> None:
        calls: list[str] = []
        self.page.set_action_callbacks(
            WorkbenchPageActions(
                resume=lambda: calls.append("resume"),
                cancel=lambda: calls.append("cancel"),
            )
        )
        self.page.set_run_snapshot(snapshot(status="running"))

        self.assertTrue(self.page.resume_btn.isEnabled())
        self.assertTrue(self.page.cancel_btn.isEnabled())
        self.page.resume_btn.click()
        self.page.cancel_btn.click()

        self.assertEqual(calls, ["resume", "cancel"])

    def test_cancel_disabled_for_terminal_or_running_run(self) -> None:
        self.page.set_action_callbacks(
            WorkbenchPageActions(cancel=lambda: None, resume=lambda: None)
        )
        self.page.set_run_snapshot(snapshot(status="completed", next_action="check"))
        self.assertFalse(self.page.cancel_btn.isEnabled())

        self.page.set_run_snapshot(snapshot(status="running"))
        self.assertTrue(self.page.cancel_btn.isEnabled())
        self.page.set_task_running(True)
        self.assertFalse(self.page.cancel_btn.isEnabled())
        self.page.set_task_running(False)
        self.assertTrue(self.page.cancel_btn.isEnabled())

    def test_host_resume_gate_survives_internal_refreshes(self) -> None:
        self.page.set_action_callbacks(
            WorkbenchPageActions(resume=lambda: None)
        )
        self.page.set_resume_enabled(False)
        self.assertFalse(self.page.resume_btn.isEnabled())

        self.page.set_run_snapshot(snapshot(status="running"))
        self.assertFalse(self.page.resume_btn.isEnabled())
        self.page.set_task_running(True)
        self.page.set_task_running(False)
        self.assertFalse(self.page.resume_btn.isEnabled())

        self.page.set_resume_enabled(True)
        self.assertTrue(self.page.resume_btn.isEnabled())

    def test_derive_button_tracks_recovery_state(self) -> None:
        calls: list[str] = []
        self.page.set_action_callbacks(
            WorkbenchPageActions(derive=lambda: calls.append("derive"))
        )
        self.page.set_run_snapshot(snapshot(status="running", next_action="resume"))
        self.assertFalse(self.page.derive_btn.isEnabled())

        self.page.set_run_snapshot(snapshot(status="failed", next_action="derive"))
        self.assertTrue(self.page.derive_btn.isEnabled())
        self.page.derive_btn.click()
        self.assertEqual(calls, ["derive"])

        self.page.set_run_snapshot(snapshot(status="completed", next_action="check"))
        self.assertFalse(self.page.derive_btn.isEnabled())

    def test_durable_preview_enables_apply(self) -> None:
        self.page.set_durable_preview(RUN_ID)

        self.assertEqual(self.page.preview_run_id(), RUN_ID)
        self.assertTrue(self.page.apply_btn.isEnabled())
        self.assertIn(RUN_ID, self.page.preview_status.text())

        self.page.clear_preview()
        self.assertEqual(self.page.preview_run_id(), "")
        self.assertFalse(self.page.apply_btn.isEnabled())

    def test_html_preview_uses_the_checked_cli_artifact(self) -> None:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as folder:
            preview = Path(folder) / "preview.html"
            preview.write_text("<html></html>", encoding="utf-8")
            self.page.set_durable_preview(RUN_ID, preview_html=str(preview))
            self.assertFalse(self.page.html_preview_link.isHidden())
            with mock.patch("gui_qt.workbench.sync_translation_page.QDesktopServices.openUrl") as open_url:
                self.page.html_preview_link.linkActivated.emit("preview")
            self.assertEqual(Path(open_url.call_args.args[0].toLocalFile()), preview)
            self.page.clear_preview()
            self.assertTrue(self.page.html_preview_link.isHidden())

    def test_run_status_renders_public_snapshot(self) -> None:
        self.page.set_run_snapshot(snapshot(status="running"))

        text = self.page.run_status_label.text()
        self.assertIn(RUN_ID, text)
        self.assertIn("执行中", text)

    def test_reset_project_clears_run_state(self) -> None:
        self.page.set_run_snapshot(snapshot(status="running"))
        self.page.set_durable_preview(RUN_ID)

        self.page.reset_project()

        self.assertEqual(self.page.run_id(), "")
        self.assertEqual(self.page.preview_run_id(), "")
        self.assertFalse(self.page.cancel_btn.isEnabled())


@gui_test_support.skip_unless_gui(MainWindow is None, IMPORT_ERROR)
class DurableSyncAppWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        app = QApplication.instance()
        if app is None:
            cls._app = QApplication([])
        else:
            cls._app = app

    def setUp(self) -> None:
        self.window = MainWindow()
        self.window._set_work_mode(
            WorkMode.SYNC_TRANSLATION,
            refresh_manifest_writeback=False,
        )
        self.runner = _FakeRunner()
        self.window.runner = self.runner
        self.window._doctor_check_completed = True
        self.window._doctor_summary_status = "ready"
        self.window.state.get_game_root = lambda: "C:/game/work"  # type: ignore[method-assign]
        self.window.state.get_batch_script_path = lambda: Path(  # type: ignore[method-assign]
            "C:/tool/gemini_translate_batch.py"
        )
        self.window._confirm_unsaved_config_before_workflow = lambda: True  # type: ignore[method-assign]
        self.window._append_log = lambda _text: None  # type: ignore[method-assign]
        self.window._clear_log_view = lambda: None  # type: ignore[method-assign]
        self.window._show_workbench_log_drawer = lambda: None  # type: ignore[method-assign]
        self.window._refresh_diagnostics_context = lambda **_kwargs: None  # type: ignore[method-assign]
        self.window._sync_work_modes_requiring_api_key = lambda: frozenset()  # type: ignore[method-assign]

    def tearDown(self) -> None:
        gui_test_support.close_main_window(self.window)
        self.window.deleteLater()

    def _finish_step(self, output: str, exit_code: int = 0) -> None:
        from gui_qt.command_dispatch import CommandKind

        self.window._active_command = CommandKind.TRANSLATION_WORKFLOW
        self.window._command_dispatcher().clear_buffer(CommandKind.TRANSLATION_WORKFLOW)
        self.window._on_cli_stdout_line_ready(output)
        self.window._on_workflow_step_finished(exit_code)

    def _finish_derive_preview(self, output: str, exit_code: int = 0) -> None:
        from gui_qt.command_dispatch import CommandKind

        self.window._active_command = CommandKind.SYNC_DERIVE_PREVIEW
        self.window._command_dispatcher().clear_buffer(CommandKind.SYNC_DERIVE_PREVIEW)
        self.window._on_cli_stdout_line_ready(output)
        self.window._on_finished(exit_code)

    def _finish_preflight(self, *, confirmed: bool = True) -> None:
        payload = {
            "strategy": "sync",
            "profile": {"id": RUN_ID, "model": "gemini-3.5-flash"},
            "project": {"root": "C:/game/work"},
            "counts": {
                "files_with_pending": 1,
                "pending_items": 4,
                "chunks": 1,
            },
            "chunk_policy": {"max_items": 60, "max_chars": 18000},
            "context_sources": {"local_context": {"before": 30, "after": 10}},
            "risks": [],
        }
        self.window._on_cli_stdout_line_ready(
            envelope("translate-preflight", status="ready", result=payload)
        )
        with mock.patch(
            "gui_qt.app.message_box_question",
            return_value="yes" if confirmed else "no",
        ):
            self.window._on_finished(0)
            QApplication.processEvents()

    def test_preflight_facts_include_cost_coverage_and_quality(self) -> None:
        payload = {
            "strategy": "sync",
            "profile": {"id": RUN_ID, "model": "gemini-3.5-flash"},
            "project": {"root": "C:/game/work"},
            "counts": {
                "files_with_pending": 1,
                "pending_items": 4,
                "chunks": 1,
            },
            "chunk_policy": {"max_items": 60, "max_chars": 18000},
            "context_sources": {"local_context": {"before": 30, "after": 10}},
            "risks": [],
            "cost": {
                "status": "known",
                "model": "gemini-3.5-flash",
                "strategy": "sync",
                "currency": "USD",
                "estimated_cost_min": 0.0123,
                "estimated_cost_max": 0.0456,
                "pricing_source": "defaults",
                "scope": "current_plan",
                "excluded": ["provider 排队与重试"],
            },
            "coverage": {
                "status": "ready",
                "completion": "confirmed",
                "classification_counts": {"translatable": 4},
                "unknown_count": 0,
                "parse_error_count": 0,
            },
            "quality_summary": {
                "status": "available",
                "finding_count": 2,
                "severity_counts": {"high": 1, "medium": 1},
            },
        }
        facts = self.window._format_translation_preflight_facts(payload)
        self.assertIn("成本：", facts)
        self.assertIn("0.0123", facts)
        self.assertIn("本次初译计划", facts)
        self.assertIn("final review / repair / embedding", facts)
        self.assertIn("文本覆盖：", facts)
        self.assertIn("translatable=4", facts)
        self.assertIn("质量摘要：", facts)
        self.assertIn("finding 2", facts)
        self.assertNotIn("质量通过", facts)

    def test_preflight_facts_unknown_and_stale_are_explicit(self) -> None:
        payload = {
            "strategy": "sync",
            "profile": {"id": RUN_ID, "model": "gemini-3.5-flash"},
            "project": {"root": "C:/game/work"},
            "counts": {
                "files_with_pending": 1,
                "pending_items": 4,
                "chunks": 1,
            },
            "chunk_policy": {"max_items": 60, "max_chars": 18000},
            "context_sources": {},
            "risks": [],
            "cost": {"status": "unknown", "reason": "pricing_unavailable"},
            "coverage": {"status": "unknown", "completion": "unknown"},
            "quality_summary": {"status": "stale", "reason": "plan_mismatch"},
        }
        facts = self.window._format_translation_preflight_facts(payload)
        self.assertIn("无法估算", facts)
        self.assertIn("不能报告为覆盖完成", facts)
        self.assertIn("过期", facts)
        self.assertNotIn("免费", facts)
        self.assertNotIn("质量通过", facts)
        self.assertNotIn("¥0", facts)
        self.assertNotIn("0.0", facts)

    def test_sugarcube_preflight_facts_show_budget_and_cli_recommendation(self) -> None:
        advice = "建议将 sugarcube.max_total_attempts_per_run 至少设为 2582。"
        budget = {"initial_requests": 2347, "max_total_attempts_per_run": 100,
                  "retry_headroom": 0, "max_elapsed_seconds": 3600, "max_in_flight": 3}
        payload = {
            "run_budget": budget,
            "glossary": {"matched": 3, "included": 2, "estimated_units": 179, "budget_per_request": 512,
                         "truncated_by_budget": 1, "truncated_by_input": 0, "cross_passage_rows_evicted": 1,
                         "omitted_terms": ["ramp"]},
            "macro_setting": {"status": "over_budget", "required_units_per_request": 600,
                              "budget_per_request": 512, "included_requests": 0, "estimated_units": 0},
            "priority_context": {"estimated_units": 179, "cross_passage_rows_evicted": 1,
                                 "same_passage_rows_evicted": 2},
            "offline_batch": {
                "request_count": 21, "part_count": 2, "jsonl_bytes": 733000,
                "parts": [{"file": "part-0001.jsonl", "request_count": 20, "jsonl_bytes": 630000,
                           "estimated_enqueued_tokens": 260000}],
            },
            "risks": [{"code": "SUGARCUBE_RUN_ATTEMPT_LIMIT", "severity": "error", "message": advice}],
        }
        facts = self.window._format_translation_preflight_facts(payload)
        self.assertIn("2347 个初始请求 / 上限 100 次 / 重试余量 0 次 / 时限 3600 秒", facts)
        self.assertIn("请求并发上限：3", facts)
        self.assertIn("术语命中 3 次，注入 2 次", facts)
        self.assertIn("跨页只读行 1 条", facts)
        self.assertIn("ramp", facts)
        self.assertIn("超出宏设定预算，整段跳过", facts)
        self.assertIn("600 / 上限 512", facts)
        self.assertIn("让出跨页行 1 条、同页行 2 条", facts)
        self.assertIn("21 个请求，2 包，733000 字节", facts)
        self.assertIn("预计排队 260000 token", facts)
        self.assertIn(advice, facts)
        del budget["max_in_flight"]
        self.assertIn("时限 3600 秒", self.window._format_translation_preflight_facts(payload))

    def test_preflight_facts_and_segmented_prompt_distinguish_budget_limits(self) -> None:
        from foundation import cli_contract
        from gui_qt.command_dispatch import CommandOutputBuffer

        payload = {
            "strategy": "sync",
            "status": "blocked",
            "run_budget": {
                "schema_version": 1,
                "engine": "rpgmaker_mv",
                "run_kind": "initial",
                "execution_mode": "direct",
                "initial_requests": 520,
                "minimum_requests": 520,
                "max_total_attempts_per_run": 100,
                "retry_headroom": 0,
                "recommended_minimum_attempts": 572,
                "max_elapsed_seconds": 3600,
                "attempt_timeout_seconds": 120,
                "recommended_elapsed_seconds": 10800,
                "max_in_flight": 1,
                "defaults": {
                    "max_total_attempts_per_run": 100,
                    "max_elapsed_seconds": 3600,
                    "attempt_timeout_seconds": 120,
                    "max_in_flight": 1,
                },
                "override_sources": {
                    "max_total_attempts_per_run": "default",
                    "max_elapsed_seconds": "default",
                    "attempt_timeout_seconds": "config:sync.timeout_seconds",
                    "max_in_flight": "default",
                },
                "frozen": {
                    "max_total_attempts_per_run": 100,
                    "max_elapsed_seconds": 3600,
                    "attempt_timeout_seconds": 120,
                    "max_in_flight": 1,
                },
                "time_estimate": {
                    "uncertain": True,
                    "uncertainty_reason": "no_historical_samples",
                    "sample_count": 0,
                    "max_in_flight": 1,
                    "estimated_min_seconds": 2600,
                    "estimated_seconds": 10400,
                    "estimated_max_seconds": 25740,
                },
                "blocked": True,
                "segmented_execution_supported": True,
            },
            "risks": [
                {
                    "code": "SYNC_RUN_ATTEMPT_BUDGET_INSUFFICIENT",
                    "severity": "error",
                    "message": "至少需要 520 次请求，超过上限 100 次",
                }
            ],
        }
        facts = self.window._format_translation_preflight_facts(payload)
        self.assertIn("预算来源", facts)
        self.assertIn("单次请求超时 120 秒", facts)
        self.assertIn("整轮时限 3600 秒", facts)
        self.assertIn("无历史延迟样本", facts)
        self.assertIn("建议值：尝试上限至少 572 次", facts)

        env = cli_contract.success_envelope(
            "translate-preflight",
            status="blocked",
            result=payload,
        )
        buf = CommandOutputBuffer(stdout_lines=[json.dumps(env, ensure_ascii=False)])
        self.window._pending_translation_start = {
            "mode": WorkMode.SYNC_TRANSLATION,
            "strategy": "sync",
            "profile_id": "",
            "readiness_identity": self.window._readiness_task_identity(),
        }
        with (
            mock.patch("gui_qt.app.message_box_question", return_value="yes") as ask,
            mock.patch("gui_qt.app.message_box_information") as info,
            mock.patch("gui_qt.app.QTimer.singleShot") as timer,
        ):
            self.window._finish_translate_preflight_command(0, buf)
        ask.assert_called_once()
        self.assertEqual(ask.call_args.kwargs.get("default"), "no")
        info.assert_not_called()
        self.assertTrue(self.window._pending_translation_start["allow_segmented_run"])
        timer.assert_called_once()

        # Mixed non-budget blocking error must stay hard-blocked.
        mixed = dict(payload)
        mixed["risks"] = [
            *payload["risks"],
            {"code": "CREDENTIAL_UNAVAILABLE", "severity": "error", "message": "缺少凭据"},
        ]
        env_mixed = cli_contract.success_envelope(
            "translate-preflight",
            status="blocked",
            result=mixed,
        )
        buf_mixed = CommandOutputBuffer(stdout_lines=[json.dumps(env_mixed, ensure_ascii=False)])
        self.window._pending_translation_start = {
            "mode": WorkMode.SYNC_TRANSLATION,
            "strategy": "sync",
            "profile_id": "",
            "readiness_identity": self.window._readiness_task_identity(),
        }
        with (
            mock.patch("gui_qt.app.message_box_question") as ask_mixed,
            mock.patch("gui_qt.app.message_box_information") as info_mixed,
        ):
            self.window._finish_translate_preflight_command(0, buf_mixed)
        ask_mixed.assert_not_called()
        info_mixed.assert_called_once()

    def test_preflight_service_payload_drives_gui_facts_and_finish_state(self) -> None:
        from execution import preflight_service
        from foundation import cli_contract
        from gui_qt.command_dispatch import CommandOutputBuffer
        from providers import model_profiles_editor as editor
        from providers import model_routing_reader as reader

        section = editor.set_defaults(
            editor.add_profile(
                editor.add_provider(
                    editor.empty_section(),
                    label="Gemini",
                    adapter="gemini",
                    provider="gemini",
                    credential_kind="api_keys_json",
                    credential_name="api_keys",
                    credential_env_name="GEMINI_API_KEY",
                ),
                label="Gemini Main",
                provider_id="gemini",
                model="gemini-3.5-flash",
            ),
            primary_profile_id="gemini-main",
            execution_strategy="sync",
        )
        routing_plan = reader.read_routing_plan({"model_routing": section})
        ctx = SimpleNamespace(
            plan_build=SimpleNamespace(
                plan=SimpleNamespace(
                    chunks=[SimpleNamespace(chunk_id="chunk-1")],
                    source_identity=SimpleNamespace(
                        to_dict=lambda: {
                            "engine": "renpy",
                            "adapter_version": "1",
                            "project_identity_digest": "d",
                            "source_snapshot_fingerprint": "f",
                            "file_digests": {"a.rpy": "s"},
                        }
                    ),
                    plan_fingerprint="fp-gui",
                ),
                requests=[
                    SimpleNamespace(
                        expected_ids=["u1", "u2"],
                        system_instruction="sys",
                        user_prompt="hello",
                        generation_config={"max_output_tokens": 512},
                    )
                ],
            ),
            routing_plan=routing_plan,
            adapter_snapshot=SimpleNamespace(
                project=SimpleNamespace(source_documents=[SimpleNamespace(file_rel_path="a.rpy")]),
                report=SimpleNamespace(
                    coverage_status="ready",
                    classification_counts={"translatable": 2},
                    invariant_errors=(),
                    source_changed_during_scan=False,
                    coverage_digest="cov-gui",
                ),
                inventory=None,
            ),
            pending_jobs=[{"file_rel_path": "a.rpy", "tasks": [{"id": "u1", "text": "hello", "line": 1}]}],
        )
        snap = preflight_service.build_sync_context_snapshot(
            ctx,
            engine="renpy",
            strategy="sync",
            config={},
            model_routing_section=section,
            base_dir="C:/game/work",
            tl_dir="C:/game/work/game/tl/schinese",
            target_language="schinese",
            chunk_max_items=60,
            chunk_max_chars=18000,
            max_output_tokens=1024,
        )
        ready_payload = preflight_service.evaluate_translate_preflight(
            preflight_service.PreflightRequest(strategy="sync"),
            snap,
            credential_loader=lambda _p: "synthetic-key",
        ).to_payload()
        blocked_payload = preflight_service.evaluate_translate_preflight(
            preflight_service.PreflightRequest(strategy="sync"),
            snap,
            credential_loader=lambda _p: "",
        ).to_payload()

        facts_ready = self.window._format_translation_preflight_facts(ready_payload)
        self.assertIn("gemini-3.5-flash", facts_ready)
        self.assertIn("成本：", facts_ready)
        self.assertIn("文本覆盖：", facts_ready)
        self.assertIn("质量摘要：", facts_ready)

        env_ready = cli_contract.success_envelope(
            "translate-preflight", status=ready_payload["status"], result=ready_payload
        )
        self.window._pending_translation_start = {
            "mode": WorkMode.SYNC_TRANSLATION,
            "strategy": "sync",
            "profile_id": "",
            "readiness_identity": self.window._readiness_task_identity(),
        }
        with (
            mock.patch("gui_qt.app.message_box_question", return_value="no") as ask_ready,
            mock.patch("gui_qt.app.message_box_information") as info_ready,
        ):
            self.window._finish_translate_preflight_command(
                0, CommandOutputBuffer(stdout_lines=[json.dumps(env_ready, ensure_ascii=False)])
            )
        ask_ready.assert_called_once()
        info_ready.assert_not_called()
        self.assertEqual(self.window._readiness_preflight_status, "ready")

        env_blocked = cli_contract.success_envelope(
            "translate-preflight", status=blocked_payload["status"], result=blocked_payload
        )
        self.window._pending_translation_start = {
            "mode": WorkMode.SYNC_TRANSLATION,
            "strategy": "sync",
            "profile_id": "",
            "readiness_identity": self.window._readiness_task_identity(),
        }
        with (
            mock.patch("gui_qt.app.message_box_question") as ask_blocked,
            mock.patch("gui_qt.app.message_box_information") as info_blocked,
        ):
            self.window._finish_translate_preflight_command(
                0, CommandOutputBuffer(stdout_lines=[json.dumps(env_blocked, ensure_ascii=False)])
            )
        ask_blocked.assert_not_called()
        info_blocked.assert_called_once()
        self.assertEqual(self.window._readiness_preflight_status, "blocked")

    def test_sugarcube_preflight_service_payloads_render_in_gui_facts(self) -> None:
        from execution import preflight_service

        base_kwargs = dict(
            schema_version=1,
            status="ready",
            plan_contract="shared_translation_plan",
            profile={"id": "sc", "label": "SC", "model": "gemini-3.5-flash", "adapter": "gemini", "provider": "gemini"},
            project={"engine": "sugarcube", "root": "C:/sc", "tl_dir": "C:/sc", "target_language": "schinese", "file_count": 1},
            counts={"files_with_pending": 1, "pending_items": 2, "chunks": 2},
            chunk_policy={"max_items": 1, "max_chars": 18000},
            source_snapshot={"engine": "sugarcube", "adapter_version": "1", "project_identity_digest": "d", "source_snapshot_fingerprint": "f", "file_count": 1},
            context_sources={"rag": False, "source_index": False, "story_memory": False, "project_analysis_brief": False, "local_context": {}, "macro_setting_file": ""},
            cost={"status": "unknown", "reason": "test"},
            coverage={"status": "ready", "confirmed": True, "completion": "confirmed", "unknown_count": 0, "parse_error_count": 0},
            quality_summary={"status": "not_available", "reason": "test"},
            credential_available=None,
            risks=(),
            environment={"python": "3.11", "platform": "nt"},
            glossary={
                "matched": 0,
                "included": 0,
                "estimated_units": 0,
                "budget_per_request": 512,
                "truncated_by_budget": 0,
                "truncated_by_input": 0,
                "cross_passage_rows_evicted": 0,
                "same_passage_rows_evicted": 0,
                "omitted_terms": [],
            },
            macro_setting={
                "status": "unconfigured",
                "included_requests": 0,
                "required_units_per_request": 0,
                "budget_per_request": 512,
                "estimated_units": 0,
            },
            priority_context={
                "estimated_units": 0,
                "cross_passage_rows_evicted": 0,
                "same_passage_rows_evicted": 0,
            },
        )
        offline_payload = preflight_service.PreflightResult(
            strategy="gemini_batch",
            run_budget=None,
            offline_batch={
                "request_count": 2,
                "part_count": 1,
                "jsonl_bytes": 256,
                "parts": [
                    {
                        "file": "part-0001.jsonl",
                        "request_count": 2,
                        "jsonl_bytes": 256,
                        "estimated_enqueued_tokens": 120,
                    }
                ],
            },
            **base_kwargs,
        ).to_payload()
        self.assertIn("run_budget", offline_payload)
        self.assertIsNone(offline_payload["run_budget"])
        offline_facts = self.window._format_translation_preflight_facts(offline_payload)
        self.assertIn("离线包共 2 个请求", offline_facts)
        self.assertIn("part-0001.jsonl", offline_facts)
        self.assertNotIn("预算来源：", offline_facts)

        sync_payload = preflight_service.PreflightResult(
            strategy="sync",
            run_budget={
                "initial_requests": 2,
                "max_total_attempts_per_run": 1,
                "retry_headroom": 0,
                "max_elapsed_seconds": 3600,
                "max_in_flight": 1,
                "attempt_timeout_seconds": 120,
                "defaults": {"max_total_attempts_per_run": 100, "max_elapsed_seconds": 3600, "max_in_flight": 1, "attempt_timeout_seconds": 120},
                "override_sources": {"max_total_attempts_per_run": "config:sugarcube.max_total_attempts_per_run", "max_elapsed_seconds": "default", "max_in_flight": "default", "attempt_timeout_seconds": "default"},
                "frozen": {"max_total_attempts_per_run": 1, "max_elapsed_seconds": 3600, "max_in_flight": 1, "attempt_timeout_seconds": 120},
            },
            **base_kwargs,
        ).to_payload()
        sync_facts = self.window._format_translation_preflight_facts(sync_payload)
        self.assertIn("预算来源：", sync_facts)
        self.assertIn("配置 sugarcube.max_total_attempts_per_run", sync_facts)


    def test_derive_budget_exhausted_prompts_segmented_confirmation(self) -> None:
        self.window.sync_translation_page.set_run_snapshot(
            snapshot(status="completed_with_errors", next_action="derive")
        )
        self.window._on_derive_durable_sync()
        self.assertEqual(len(self.runner.calls), 1)
        self.assertEqual(
            self.runner.calls[0][1],
            ["sync-derive", RUN_ID, "--preview", "--output", "json", "--non-interactive"],
        )
        preview_env = cli_contract.success_envelope(
            "sync-derive",
            status="preview",
            result={
                "preview_only": True,
                "source_run_id": RUN_ID,
                "engine": "renpy",
                "model_change_detected": False,
                "dimensions": {},
                "summary": {
                    "total_items": 10,
                    "reusable_translation_items": 2,
                    "opt_in_reusable_translation_items": 0,
                    "retranslate_items": 8,
                    "total_chunks": 2,
                    "reused_complete_chunks": 0,
                    "reused_partial_chunks": 1,
                    "dispatch_chunks": 2,
                    "retrieval_enabled": True,
                    "reusable_retrieval_chunks": 2,
                    "re_retrieve_chunks": 0,
                    "estimated_new_embedding_chunks": 0,
                },
                "outcome_unknown": {"count": 0, "decision_required": False},
            },
        )
        with mock.patch.object(
            self.window, "_prompt_derive_options_from_preview", return_value={},
        ):
            self._finish_derive_preview(json.dumps(preview_env, ensure_ascii=False), exit_code=0)
        QApplication.processEvents()
        self.assertEqual(len(self.runner.calls), 2)
        self.assertEqual(
            self.runner.calls[1][1],
            ["sync-derive", RUN_ID, "--output", "json", "--non-interactive"],
        )

        budget_details = {
            "run_kind": "derive",
            "execution_mode": "direct",
            "source_run_id": RUN_ID,
            "minimum_requests": 200,
            "max_total_attempts_per_run": 100,
            "recommended_minimum_attempts": 220,
            "max_elapsed_seconds": 3600,
            "attempt_timeout_seconds": 120,
            "max_in_flight": 1,
            "segmented_execution_supported": True,
            "blocked": True,
        }
        error_env = cli_contract.error_envelope(
            "sync-derive",
            code="SYNC_RUN_BUDGET_EXHAUSTED",
            message="预算不足",
            suggested_action="configure_sync_run_budget",
            details=budget_details,
        )
        with mock.patch("gui_qt.app.message_box_question", return_value="yes") as ask:
            self._finish_step(json.dumps(error_env, ensure_ascii=False), exit_code=1)
        QApplication.processEvents()
        ask.assert_called_once()
        self.assertEqual(ask.call_args.kwargs.get("default"), "no")
        self.assertEqual(len(self.runner.calls), 3)
        self.assertEqual(
            self.runner.calls[2][1],
            ["sync-derive", RUN_ID, "--allow-segmented-run", "--output", "json", "--non-interactive"],
        )

    def test_sugarcube_preflight_facts_show_deduplicated_glossary_hits(self) -> None:
        from quality_review.translation_plan import retrieve_lexical_glossary_hits

        hits = retrieve_lexical_glossary_hits(
            [{'text': 'Pay credits, or let us in.'}],
            normalize_map={'Credits': '积分', 'credits': '积分', 'US': '美国'},
        )
        self.assertEqual([hit['source'] for hit in hits], ['credits'])
        facts = self.window._format_translation_preflight_facts({
            'run_budget': {'initial_requests': 1, 'max_total_attempts_per_run': 100,
                           'retry_headroom': 99, 'max_elapsed_seconds': 3600},
            'glossary': {'matched': len(hits), 'included': len(hits), 'estimated_units': 40,
                         'budget_per_request': 512, 'truncated_by_budget': 0, 'truncated_by_input': 0,
                         'cross_passage_rows_evicted': 0},
        })
        self.assertIn('术语命中 1 次，注入 1 次', facts)

    def test_sugarcube_batch_button_starts_only_offline_preflight(self) -> None:
        with (
            mock.patch.object(self.window, "_active_project_engine", return_value="sugarcube"),
            mock.patch.object(self.window, "_select_sugarcube_batch_profile", return_value='gemini-batch'),
            mock.patch.object(self.window, "_start_cli_command", return_value=True) as start,
        ):
            self.window._start_sugarcube_batch_preflight()
        self.assertTrue(self.window._pending_translation_start["offline_batch"])
        self.assertEqual(start.call_args.args[0], "translate_preflight")
        self.assertEqual(start.call_args.args[2], ['translate-preflight', '--strategy', 'gemini_batch',
                                                  '--profile', 'gemini-batch', '--output', 'json', '--non-interactive'])

    def test_sugarcube_batch_page_routes_to_its_preflight_and_manifest_actions(self) -> None:
        with (
            mock.patch.object(self.window, '_active_project_engine', return_value='sugarcube'),
            mock.patch.object(self.window, '_confirm_unsaved_config_before_workflow', return_value=True),
            mock.patch.object(self.window, '_start_sugarcube_batch_preflight') as preflight,
            mock.patch.object(self.window, '_start_sugarcube_batch_operation') as operations,
        ):
            self.window._set_work_mode(WorkMode.BATCH_TRANSLATION, refresh_manifest_writeback=False)
            state = self.window._batch_translation_action_state(running=False)
            self.assertIn('离线预检', state.controls['start'][2])
            self.assertIn('分包管理', state.controls['resume'][2])
            self.assertNotIn('probe', state.controls)
            self.assertIn('SugarCube Batch', self.window._engine_work_mode_hint(WorkMode.BATCH_TRANSLATION))
            self.window._on_batch_translation_page_action('start')
            self.window._on_batch_translation_page_action('resume')
        preflight.assert_called_once_with()
        operations.assert_called_once_with()

    def test_sugarcube_batch_build_selects_only_batch_capable_profiles(self) -> None:
        with (
            mock.patch.object(self.window, '_active_project_engine', return_value='sugarcube'),
            mock.patch.object(self.window.state, 'load_translator_config', return_value={'model_routing': {}}),
            mock.patch('providers.model_routing_reader.profile_strategy_choices', return_value={'profiles': [
                {'id': 'sync-only', 'label': 'Sync', 'model': 'other', 'strategies': ('sync',)},
                {'id': 'sc-batch', 'label': 'Batch', 'model': 'gemini-flash', 'strategies': ('sync', 'gemini_batch')},
            ]}),
            mock.patch('gui_qt.app.input_dialog_text', return_value=('new-package', True)),
            mock.patch('gui_qt.app.input_dialog_item', side_effect=[
                ('创建本地分包', True), ('Batch · gemini-flash [sc-batch]', True),
            ]) as choose,
            mock.patch.object(self.window, '_start_cli_command', return_value=True) as start,
        ):
            self.window._start_sugarcube_batch_operation()
        self.assertEqual(choose.call_args.args[3], ['使用项目的 Batch 路由', 'Batch · gemini-flash [sc-batch]'])
        self.assertEqual(start.call_args.args[2], ['sugarcube-batch-build', '--output-dir', 'new-package',
                                                  '--profile', 'sc-batch', '--output', 'json', '--non-interactive'])

    def test_sugarcube_batch_check_opens_only_the_bound_html(self) -> None:
        from hashlib import sha256
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            preview = (Path(tmp) / 'preview.html').resolve()
            html = b'<html><body>checked</body></html>'
            preview.write_bytes(html)
            envelope = cli_contract.success_envelope('check', status='safe', result={
                'check': {'writeback_gate': {'decision': 'allow'}}, 'preview_html': str(preview),
                'binding': {'preview_sha256': sha256(html).hexdigest()},
            }, artifacts={'preview_html': str(preview)})
            with (
                mock.patch('gui_qt.app.message_box_question', return_value='yes') as confirm,
                mock.patch('gui_qt.app.QDesktopServices.openUrl', return_value=True) as browser,
                mock.patch('gui_qt.app.message_box_warning') as warning,
            ):
                for changed in (False, True):
                    if changed:
                        preview.write_bytes(b'Changed after check')
                    from gui_qt.command_dispatch import CommandKind

                    self.window._active_command = CommandKind.SUGARCUBE_BATCH
                    self.window._command_dispatcher().clear_buffer(CommandKind.SUGARCUBE_BATCH)
                    self.window._on_cli_stdout_line_ready(json.dumps(envelope))
                    self.window._finish_sugarcube_batch_operation()
            self.assertEqual(confirm.call_count, 2)
            browser.assert_called_once()
            self.assertEqual(Path(browser.call_args.args[0].toLocalFile()), preview)
            warning.assert_called_once()

    def test_sugarcube_batch_operator_dispatches_explicit_part_and_shows_parent_progress(self) -> None:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(json.dumps({"kind": "sugarcube_gemini_batch_offline"}), encoding="utf-8")
            with (
                mock.patch.object(self.window, "_active_project_engine", return_value="sugarcube"),
                mock.patch("gui_qt.app.input_dialog_item", return_value=("提交分包", True)),
                mock.patch("gui_qt.app.input_dialog_int", return_value=(2, True)),
                mock.patch("gui_qt.app.QFileDialog.getOpenFileName", return_value=(str(manifest), "")),
                mock.patch("gui_qt.app.message_box_question", side_effect=("no", "yes")),
                mock.patch.object(self.window, "_submit_max_cost_from_config", return_value=4.0),
                mock.patch.object(self.window, "_start_cli_command", return_value=True) as start,
            ):
                self.window._start_sugarcube_batch_operation()
                start.assert_not_called()
                self.window._start_sugarcube_batch_operation()
                self.assertEqual(start.call_args.args[0], "sugarcube_batch")
                self.assertEqual(start.call_args.args[2], ["submit", str(manifest.resolve()), "--part", "2", "--max-cost", "4.0",
                                                           "--output", "json", "--non-interactive"])

        self.window._active_command = "sugarcube_batch"
        self.window._on_cli_stdout_line_ready(json.dumps(cli_contract.success_envelope(
            "status", status="incomplete", result={"valid_items": 7, "expected_items": 9, "unresolved_items": 2,
                "parts": [{"part": 2, "file": "part-0002.jsonl", "job_state": "JOB_STATE_SUCCEEDED",
                           "request_count": 3, "accepted_items": 7, "unresolved_items": 2}]}, artifacts={},
        )))
        with mock.patch("gui_qt.app.message_box_information") as info:
            self.window._finish_sugarcube_batch_operation()
        self.assertIn("7/9", info.call_args.args[2])
        self.assertIn("JOB_STATE_SUCCEEDED", info.call_args.args[2])

    def test_sugarcube_batch_gap_recovery_starts_only_after_explicit_confirmation(self) -> None:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(json.dumps({"kind": "sugarcube_gemini_batch_offline"}), encoding="utf-8")
            with (
                mock.patch.object(self.window, "_active_project_engine", return_value="sugarcube"),
                mock.patch("gui_qt.app.input_dialog_item", return_value=("启动或继续 Sync 补译", True)),
                mock.patch("gui_qt.app.QFileDialog.getOpenFileName", return_value=(str(manifest), "")),
                mock.patch("gui_qt.app.message_box_question", side_effect=("no", "yes")),
                mock.patch.object(self.window, "_start_cli_command", return_value=True) as start,
            ):
                self.window._start_sugarcube_batch_operation()
                start.assert_not_called()
                self.window._start_sugarcube_batch_operation()
                self.assertEqual(start.call_args.args[2], ["sugarcube-batch-sync", str(manifest.resolve()),
                                                            "--output", "json", "--non-interactive"])
            retry_path = str(Path(tmp) / 'retry' / 'manifest.json')
        self.window._active_command = "sugarcube_batch"
        self.window._on_cli_stdout_line_ready(json.dumps(cli_contract.success_envelope(
            "sugarcube-batch-retry", status="retry_built", artifacts={}, result={
                "valid_items": 7, "expected_items": 9, "unresolved_items": 2, "parts": [],
                "collection_complete": False, "retry_number": 1, "retry_manifest_path": retry_path,
                "retry_packages": [{"retry": 1, "manifest_path": retry_path, "parts": []}],
            },
        )))
        with mock.patch("gui_qt.app.message_box_information") as info:
            self.window._finish_sugarcube_batch_operation()
        self.assertEqual(self.window._sugarcube_batch_manifest, retry_path)
        self.assertIn("已创建第 1 轮小 Batch", info.call_args.args[2])

    def test_preflight_facts_missing_summary_keys_do_not_crash(self) -> None:
        payload = {
            "strategy": "sync",
            "profile": {"id": RUN_ID, "model": "gemini-3.5-flash"},
            "project": {"root": "C:/game/work"},
            "counts": {
                "files_with_pending": 1,
                "pending_items": 4,
                "chunks": 1,
            },
            "chunk_policy": {"max_items": 60, "max_chars": 18000},
            "context_sources": {},
            "risks": [],
        }
        facts = self.window._format_translation_preflight_facts(payload)
        self.assertIn("成本：", facts)
        self.assertIn("文本覆盖：", facts)
        self.assertIn("质量摘要：", facts)
        self.assertIn("无法估算", facts)
        self.assertNotIn("质量通过", facts)
        self.assertNotIn("免费", facts)
        empty_facts = self.window._format_translation_preflight_facts({})
        self.assertIn("成本：", empty_facts)
        self.assertNotIn("质量通过", empty_facts)

    def test_start_sync_translation_runs_durable_sync_start(self) -> None:
        self.window._on_start_translation()
        self._finish_preflight()

        self.assertEqual(len(self.runner.calls), 2)
        script, args = self.runner.calls[1]
        self.assertEqual(script, Path("C:/tool/gemini_translate_batch.py"))
        self.assertEqual(args, ["sync-start", "--output", "json", "--non-interactive"])
        self.assertIsInstance(self.window._workflow, SyncTranslationWorkflow)

    def test_query_embedding_retry_requires_workbench_confirmation(self) -> None:
        token = "a" * 64
        output = json.dumps(cli_contract.error_envelope(
            "sync-start",
            code="SYNC_PLAN_QUERY_OUTCOME_UNKNOWN",
            message="No saved query response",
            details={"confirmation_token": token},
        ))
        for answer in ("no", "yes"):
            with self.subTest(answer=answer):
                self.window._workflow = SyncTranslationWorkflow.start_new(profile_id="translation-profile")
                self.runner.calls.clear()

                with mock.patch("gui_qt.app.message_box_question", return_value=answer) as confirm:
                    self._finish_step(output, exit_code=1)
                    QApplication.processEvents()

                confirm.assert_called_once()
                self.assertEqual(confirm.call_args.kwargs["default"], "no")
                if answer == "yes":
                    self.assertEqual(self.runner.calls[0][1], [
                        "sync-start", "--profile", "translation-profile",
                        "--retry-unknown-embedding", token, "--output", "json", "--non-interactive",
                    ])
                else:
                    self.assertEqual(self.runner.calls, [])
                    self.assertIsNone(self.window._workflow)

    def test_rag_batch_retry_requires_workbench_confirmation(self) -> None:
        token = "b" * 64
        output = envelope("apply", status="already_applied", result={
            "apply": {
                "last_apply_result": "already_applied",
                "rag_recovery": {"pending_files": 1, "unknown_batches": 1, "confirmation_token": token},
            },
        })
        page = self.window.sync_translation_page
        for answer in ("no", "yes"):
            with self.subTest(answer=answer):
                self.window._workflow = SyncTranslationWorkflow.apply_run(RUN_ID)
                self.runner.calls.clear()
                with mock.patch("gui_qt.app.message_box_question", return_value=answer) as confirm:
                    self._finish_step(output, exit_code=cli_contract.EXIT_NEEDS_ACTION)
                    QApplication.processEvents()
                confirm.assert_called_once()
                self.assertEqual(confirm.call_args.kwargs["default"], "no")
                self.assertIn("重复计费", confirm.call_args.args[2])
                if answer == "yes":
                    self.assertEqual(self.runner.calls[0][1], [
                        "apply", RUN_ID, "--retry-unknown-rag", token, "--output", "json", "--non-interactive",
                    ])
                else:
                    self.assertEqual(self.runner.calls, [])
                    self.assertIsNone(self.window._workflow)
                    self.assertTrue(page.history_recovery_pending)
                    self.assertEqual(page.apply_btn.text(), "继续更新历史库")

    def test_completed_start_chains_check_and_exposes_preview(self) -> None:
        self.window._on_start_translation()
        self._finish_preflight()
        self._finish_step(
            envelope(
                "sync-start",
                result={
                    **snapshot(status="completed", next_action="check"),
                },
                artifacts={"run_dir": "C:/runs/run1"},
            )
        )

        # should_continue schedules the check step on the next event-loop turn.
        QApplication.processEvents()

        self.assertEqual(len(self.runner.calls), 3)
        self.assertEqual(
            self.runner.calls[2][1],
            ["check", RUN_ID, "--output", "json", "--non-interactive"],
        )
        page = self.window.sync_translation_page
        self.assertEqual(page.run_id(), RUN_ID)
        self.assertIn(RUN_ID, page.run_status_label.text())

        self._finish_step(
            envelope(
                "check",
                status="safe",
                result={
                    "check": {
                        "check_status": "ready",
                        "safety_level": "safe",
                        "writeback_gate": {"decision": "allow"},
                    }
                },
                artifacts={"preview_html": "C:/runs/run1/sugarcube_preview.html"},
            )
        )

        self.assertEqual(page.preview_run_id(), RUN_ID)
        self.assertTrue(page.apply_btn.isEnabled())
        self.assertFalse(page.html_preview_link.isHidden())
        self.assertFalse(self.window.kill_btn.isEnabled())
        self.assertIn("运行 ID", page.status_section.facts_label.text())

    def test_stopping_local_worker_locates_run_without_resuming(self) -> None:
        with mock.patch.object(self.window, "_durable_status_polling_supported", return_value=True):
            self.window._on_start_translation()
            self._finish_preflight()
        path = Path(self.runner.calls[1][1][-1])
        path.write_text(json.dumps({"run_id": RUN_ID}), encoding="utf-8")

        self._finish_step("Traceback: local worker killed\n", exit_code=1)
        QApplication.processEvents()

        # The locator query is read-only: no resume, no cancel, no check.
        self.assertEqual(
            self.runner.calls[2][1],
            ["sync-status", "--run-id", RUN_ID, "--output", "json", "--non-interactive"],
        )
        commands = [args[0] for _script, args in self.runner.calls]
        self.assertNotIn("sync-resume", commands)
        self.assertNotIn("sync-cancel", commands)

        self._finish_step(
            envelope(
                "sync-status",
                status="running",
                result=snapshot(status="running", next_action="resume"),
            )
        )
        page = self.window.sync_translation_page
        self.assertEqual(page.run_id(), RUN_ID)
        self.assertTrue(page.resume_btn.isEnabled())
        self.assertTrue(page.cancel_btn.isEnabled())
        self.assertIsNone(self.window._workflow)

    def test_status_polling_is_skipped_for_unit_test_runners(self) -> None:
        self.window._on_start_translation()
        self._finish_preflight()

        self.assertFalse(self.window._durable_status_poll_active)
        self.assertFalse(self.window._durable_status_poll_timer.isActive())

    def test_sync_start_step_starts_live_status_poll(self) -> None:
        with mock.patch.object(
            self.window,
            "_durable_status_polling_supported",
            return_value=True,
        ):
            self.window._on_start_translation()
            self._finish_preflight()

        self.assertTrue(self.window._durable_status_poll_active)
        self.assertTrue(self.window._durable_status_poll_timer.isActive())
        self.window._stop_durable_status_poll()

    def test_terminal_run_step_stops_live_status_poll(self) -> None:
        with mock.patch.object(
            self.window,
            "_durable_status_polling_supported",
            return_value=True,
        ):
            self.window._on_start_translation()
            self._finish_preflight()
            self.assertTrue(self.window._durable_status_poll_active)

            self._finish_step(
                envelope(
                    "sync-start",
                    result={**snapshot(status="completed", next_action="check")},
                )
            )
            QApplication.processEvents()

        self.assertFalse(self.window._durable_status_poll_active)
        self.assertFalse(self.window._durable_status_poll_timer.isActive())

    def test_new_run_poll_uses_identity_file_and_explicit_id(self) -> None:
        runner = mock.Mock()
        runner.is_active.return_value = False
        step = SimpleNamespace(key="sync-start", args=["sync-start"])
        with mock.patch.object(self.window, "_durable_status_polling_supported", return_value=True):
            args = self.window._durable_status_launch_args(step)
        self.assertEqual(args[-2], "--run-id-file")
        self.window._durable_status_poll_active = True

        with mock.patch.object(self.window, "_get_durable_status_runner", return_value=runner):
            self.window._poll_durable_status()
            runner.run.assert_not_called()
            Path(args[-1]).write_text(json.dumps({"run_id": RUN_ID}), encoding="utf-8")
            self.window._poll_durable_status()

        self.assertEqual(self.window._durable_status_run_id, RUN_ID)
        self.assertEqual(
            runner.run.call_args.args[1],
            ["sync-status", "--run-id", RUN_ID, "--output", "json", "--non-interactive"],
        )
        self.window._stop_durable_status_poll()

    def test_status_poll_ignores_snapshot_before_run_identity_is_known(self) -> None:
        self.window._durable_status_poll_active = True
        self.window._durable_status_run_id = ""
        self.window._durable_status_output_lines = [
            envelope(
                "sync-status",
                status="running",
                result=snapshot(status="running", next_action="resume"),
            )
        ]

        self.window._on_durable_status_finished(0)

        self.assertEqual(self.window.sync_translation_page.run_id(), "")

    def test_poll_identity_inherits_the_active_workflow_run_id(self) -> None:
        self.window._workflow = SimpleNamespace(run_id=RUN_ID)

        with mock.patch.object(
            self.window,
            "_durable_status_polling_supported",
            return_value=True,
        ):
            self.window._maybe_start_durable_status_poll(
                SimpleNamespace(key="sync-resume")
            )

        self.assertEqual(self.window._durable_status_run_id, RUN_ID)
        self.assertTrue(self.window._durable_status_poll_active)
        self.window._stop_durable_status_poll()

    def test_status_poll_ignores_a_different_run_identity(self) -> None:
        self.window._durable_status_poll_active = True
        self.window._durable_status_run_id = "sync-run-v1-other"
        self.window._durable_status_output_lines = [
            envelope(
                "sync-status",
                status="running",
                result=snapshot(status="running", next_action="resume"),
            )
        ]

        self.window._on_durable_status_finished(0)

        self.assertEqual(self.window.sync_translation_page.run_id(), "")

    def test_rejected_cli_start_does_not_start_live_status_poll(self) -> None:
        class _RejectingRunner(_FakeRunner):
            def run(self, script, args) -> bool:
                super().run(script, args)
                return False

        self.window.runner = _RejectingRunner()
        with (
            mock.patch.object(
                self.window,
                "_durable_status_polling_supported",
                return_value=True,
            ),
            mock.patch("gui_qt.app.message_box_information") as info,
        ):
            self.window._on_start_translation()
            self._finish_preflight()

        info.assert_called_once()
        self.assertFalse(self.window._durable_status_poll_active)
        self.assertFalse(self.window._durable_status_poll_timer.isActive())

    def test_status_poll_updates_page_with_live_snapshot(self) -> None:
        class _StatusRunner:
            def __init__(self) -> None:
                self.calls: list[list[str]] = []

            def is_active(self) -> bool:
                return False

            def run(self, _script, args):
                self.calls.append(list(args))
                return True

            def kill(self) -> None:
                return None

        status_runner = _StatusRunner()
        self.window._durable_status_runner = status_runner
        self.window._durable_status_poll_active = True
        self.window._durable_status_run_id = RUN_ID

        self.window._poll_durable_status()
        self.assertEqual(
            status_runner.calls[0],
            ["sync-status", "--run-id", RUN_ID, "--output", "json", "--non-interactive"],
        )
        self.window._durable_status_output_lines = [
            envelope(
                "sync-status",
                status="running",
                result=snapshot(status="running", next_action="resume"),
                artifacts={"run_dir": "C:/runs/run1"},
            )
        ]
        self.window._on_durable_status_finished(0)

        page = self.window.sync_translation_page
        self.assertEqual(page.run_id(), RUN_ID)
        self.assertIn("3/4", page.status_section.facts_label.text())

        self.window._stop_durable_status_poll()
        self.assertFalse(self.window._durable_status_poll_active)
        self.assertFalse(self.window._durable_status_poll_timer.isActive())

    def test_live_pause_uses_side_runner_and_paused_resume_confirms_generation(self):
        from PySide6.QtWidgets import QDialog, QSpinBox

        page = self.window.sync_translation_page
        data = snapshot()
        data["dispatch_control"] = {"supported": True, "generation": 0}
        page.set_task_running(True)
        page.set_run_snapshot(data)
        self.assertTrue(page.pause_btn.isEnabled())
        with mock.patch("gui_qt.app.CliRunner") as runner:
            page.pause_btn.click()
            self.assertEqual(runner.return_value.run.call_args.args[1], [
                "sync-pause", RUN_ID, "--output", "json", "--non-interactive",
            ])
        self.assertFalse(self.runner.calls)
        page.set_task_running(False)
        data.update(run_status="paused", dispatch_control={"supported": True, "generation": 23},
                    policy={"max_in_flight": 1, "max_elapsed_seconds": 100, "max_total_attempts_per_run": 10},
                    budget_usage={"attempts_used": 4, "attempts_remaining": 6,
                                  "elapsed_seconds": 10, "remaining_seconds": 90})

        def confirm(dialog):
            dialog.findChildren(QSpinBox)[0].setValue(2)
            return QDialog.DialogCode.Accepted

        self.window._on_resume_durable_sync()
        with mock.patch.object(QDialog, "exec", confirm):
            self._finish_step(envelope("sync-status", status="paused", result=data))
        QApplication.processEvents()
        self.assertEqual(self.runner.calls[-1][1], [
            "sync-resume", RUN_ID, "--pause-generation", "23", "--max-in-flight", "2",
            "--output", "json", "--non-interactive",
        ])

    def test_dismissing_pause_settings_never_starts_resume_or_check(self):
        data = snapshot(status="paused")
        self.window._on_resume_durable_sync()
        with mock.patch.object(self.window, "_paused_resume_args", return_value=None):
            self._finish_step(envelope("sync-status", status="paused", result=data))
        QApplication.processEvents()
        self.assertEqual(len(self.runner.calls), 1)
        self.assertFalse(self.window._task_running)

    def test_resume_button_queries_latest_durable_run(self) -> None:
        self.window._on_resume_durable_sync()

        self.assertEqual(len(self.runner.calls), 1)
        self.assertEqual(
            self.runner.calls[0][1],
            ["sync-status", "--latest", "--output", "json", "--non-interactive"],
        )

        self._finish_step(
            envelope(
                "sync-status",
                status="running",
                result=snapshot(status="running", next_action="resume"),
            )
        )
        QApplication.processEvents()

        self.assertEqual(
            self.runner.calls[1][1],
            ["sync-resume", RUN_ID, "--output", "json", "--non-interactive"],
        )

    def test_derive_without_unknown_runs_preview_then_sync_derive(self) -> None:
        self.window.sync_translation_page.set_run_snapshot(
            snapshot(status="failed", next_action="derive")
        )
        self.window._on_derive_durable_sync()

        self.assertEqual(len(self.runner.calls), 1)
        self.assertEqual(
            self.runner.calls[0][1],
            ["sync-derive", RUN_ID, "--preview", "--output", "json", "--non-interactive"],
        )
        preview_env = cli_contract.success_envelope(
            "sync-derive",
            status="preview",
            result={"preview_only": True, "source_run_id": RUN_ID, "summary": {}, "outcome_unknown": {"count": 0}},
        )
        with mock.patch.object(
            self.window, "_prompt_derive_options_from_preview", return_value={},
        ):
            self._finish_derive_preview(json.dumps(preview_env, ensure_ascii=False), exit_code=0)
        QApplication.processEvents()
        self.assertEqual(len(self.runner.calls), 2)
        self.assertEqual(
            self.runner.calls[1][1],
            ["sync-derive", RUN_ID, "--output", "json", "--non-interactive"],
        )

    def test_derive_with_unknown_uses_explicit_exclude_after_preview(self) -> None:
        self.window.sync_translation_page.set_run_snapshot(
            snapshot(status="failed", next_action="derive", unknown=2)
        )
        self.window._on_derive_durable_sync()
        preview_env = cli_contract.success_envelope(
            "sync-derive",
            status="preview",
            result={"preview_only": True, "source_run_id": RUN_ID, "summary": {}, "outcome_unknown": {"count": 2}},
        )
        with mock.patch.object(
            self.window,
            "_prompt_derive_options_from_preview",
            return_value={"exclude_unknown": True},
        ):
            self._finish_derive_preview(json.dumps(preview_env, ensure_ascii=False), exit_code=0)
        QApplication.processEvents()
        self.assertEqual(
            self.runner.calls[1][1],
            [
                "sync-derive",
                RUN_ID,
                "--exclude-unknown",
                "--output",
                "json",
                "--non-interactive",
            ],
        )

    def test_derive_model_change_and_no_reuse_context_flags_after_preview(self) -> None:
        self._check_updated_derive_preview(model=True, refresh=True)

    def test_derive_refresh_context_alone_recalculates_before_dispatch(self) -> None:
        self._check_updated_derive_preview(model=False, refresh=True)

    def test_derive_model_reuse_alone_can_cancel_new_budget(self) -> None:
        self._check_updated_derive_preview(model=True, refresh=False, cancel=True)

    def test_derive_failed_refresh_never_dispatches(self) -> None:
        self._check_updated_derive_preview(model=False, refresh=True, fail=True)

    def test_derive_stale_refresh_policy_never_dispatches(self) -> None:
        self._check_updated_derive_preview(model=True, refresh=True, stale=True)

    def _check_updated_derive_preview(self, *, model, refresh, cancel=False, fail=False, stale=False):
        self.window.sync_translation_page.set_run_snapshot(
            snapshot(status="completed_with_errors", next_action="derive")
        )
        with mock.patch.object(self.window, "_selected_translation_profile_id", return_value="new_effort"):
            self.window._on_derive_durable_sync()
        initial = {
            "preview_only": True, "source_run_id": RUN_ID, "model_change_detected": model,
            "summary": {"opt_in_reusable_translation_items": 3, "reusable_retrieval_chunks": 2},
        }
        options = {}
        flags = ["--profile", "new_effort"]
        if model:
            options["reuse_accepted_on_model_change"] = True
            flags.append("--reuse-accepted-on-model-change")
        if refresh:
            options["reuse_frozen_context"] = False
            flags.append("--no-reuse-frozen-context")
        with mock.patch.object(self.window, "_prompt_derive_options_from_preview", return_value=options):
            self._finish_derive_preview(json.dumps(cli_contract.success_envelope(
                "sync-derive", status="preview", result=initial,
            )))
        QApplication.processEvents()
        suffix = [*flags, "--output", "json", "--non-interactive"]
        self.assertEqual(len(self.runner.calls), 2)
        self.assertEqual(self.runner.calls[1][1], ["sync-derive", RUN_ID, "--preview", *suffix])
        if fail:
            with mock.patch("gui_qt.app.message_box_information") as info:
                self._finish_derive_preview("invalid", exit_code=1)
            info.assert_called_once()
            self.assertEqual(len(self.runner.calls), 2)
            return

        pending = 3 if refresh else 0
        updated = {
            **initial,
            "reuse_policy": {"reuse_accepted_on_model_change": model, "reuse_frozen_context": not refresh},
            "summary": {"total_items": 3, "reusable_translation_items": 3 - pending, "retranslate_items": pending},
            "run_budget": {"run_kind": "derive", "pending_dispatch_items": pending},
        }
        if stale:
            updated["reuse_policy"]["reuse_frozen_context"] = True
            with mock.patch("gui_qt.app.message_box_information") as info:
                self._finish_derive_preview(json.dumps(cli_contract.success_envelope(
                    "sync-derive", status="preview", result=updated,
                )))
            info.assert_called_once()
            self.assertEqual(len(self.runner.calls), 2)
            return
        with mock.patch("gui_qt.app.message_box_question", return_value="no" if cancel else "yes") as ask:
            self._finish_derive_preview(json.dumps(cli_contract.success_envelope(
                "sync-derive", status="preview", result=updated,
            )))
        QApplication.processEvents()
        ask.assert_called_once()
        self.assertIn(f"可直接复用 {3 - pending} 条，需翻译 {pending} 条", ask.call_args.args[2])
        self.assertIn(f"待派发 {pending} 条", ask.call_args.args[2])
        self.assertEqual(ask.call_args.kwargs["default"], "no")
        self.assertEqual(len(self.runner.calls), 2 if cancel else 3)
        if not cancel:
            self.assertEqual(self.runner.calls[2][1], ["sync-derive", RUN_ID, *suffix])

    def test_derive_preview_failure_stops_without_starting_derive(self) -> None:
        self.window.sync_translation_page.set_run_snapshot(
            snapshot(status="failed", next_action="derive")
        )
        self.window._on_derive_durable_sync()
        error_env = cli_contract.error_envelope(
            "sync-derive",
            code="SYNC_RUN_STORAGE_ERROR",
            message="source durable run failed integrity verification",
        )
        with mock.patch("gui_qt.app.message_box_information") as info:
            self._finish_derive_preview(json.dumps(error_env, ensure_ascii=False), exit_code=1)
        QApplication.processEvents()
        info.assert_called_once()
        self.assertEqual(len(self.runner.calls), 1)

    def test_unknown_in_scope_requires_explicit_retry_or_cancel(self) -> None:
        from PySide6.QtWidgets import QDialog, QPushButton, QRadioButton

        payload = {"outcome_unknown": {"count": 2, "in_scope_count": 1}}
        def fake_exec(dialog):
            exclude, retry = dialog.findChildren(QRadioButton)
            confirm = dialog.findChild(QPushButton, "primary_btn")
            self.assertFalse(exclude.isEnabled())
            self.assertFalse(retry.isChecked())
            self.assertFalse(confirm.isEnabled())
            retry.click()
            self.assertTrue(confirm.isEnabled())
            return QDialog.DialogCode.Accepted

        with mock.patch("gui_qt.app.QDialog.exec", new=fake_exec):
            result = self.window._prompt_derive_options_from_preview(RUN_ID, payload)
        self.assertEqual(result, {"retry_unknown": True})

    def test_derive_preview_dialog_defaults_model_reuse_unchecked(self) -> None:
        from PySide6.QtWidgets import QCheckBox, QDialog, QLabel, QPushButton

        payload = {
            "preview_only": True,
            "source_run_id": RUN_ID,
            "engine": "renpy",
            "model_change_detected": True,
            "model_comparison": {
                "source": {"provider": "openai", "model": "demo-a", "reasoning_effort": "low"},
                "current": {"provider": "openai", "model": "demo-a", "reasoning_effort": "high"},
            },
            "dimensions": {
                "source_and_text": {"changed": False, "reasons": []},
                "structure_protection": {"changed": False, "reasons": []},
                "glossary_and_context": {"changed": False, "reasons": []},
                "model_and_params": {"changed": True, "reasons": ["reasoning_effort_changed"]},
                "run_policy": {"changed": False, "reasons": []},
            },
            "summary": {
                "total_items": 10,
                "reusable_translation_items": 0,
                "opt_in_reusable_translation_items": 7,
                "retranslate_items": 10,
                "total_chunks": 2,
                "reused_complete_chunks": 0,
                "reused_partial_chunks": 0,
                "dispatch_chunks": 2,
                "retrieval_enabled": True,
                "reusable_retrieval_chunks": 2,
                "re_retrieve_chunks": 0,
                "estimated_new_embedding_chunks": 0,
            },
            "outcome_unknown": {"count": 0, "decision_required": False},
        }
        observed: list[tuple[str, bool]] = []
        labels: list[str] = []

        def fake_exec(dialog):
            for cb in dialog.findChildren(QCheckBox):
                observed.append((cb.text(), cb.isChecked()))
            for lbl in dialog.findChildren(QLabel):
                labels.append(lbl.text())
            button = dialog.findChild(QPushButton, "primary_btn")
            for checkbox in dialog.findChildren(QCheckBox):
                checkbox.click()
                self.assertEqual(button.text(), "更新预览和预算")
                checkbox.click()
                self.assertEqual(button.text(), "复用结果新建任务")
            return QDialog.DialogCode.Accepted

        with mock.patch("gui_qt.app.QDialog.exec", new=fake_exec):
            result = self.window._prompt_derive_options_from_preview(RUN_ID, payload)
        self.assertEqual(result, {})
        self.assertEqual(len(observed), 2)
        self.assertFalse(observed[0][1])  # model-change reuse defaults unchecked
        self.assertTrue(observed[1][1])   # frozen context reuse defaults checked
        self.assertTrue(
            any("全部重译" in text for text in labels),
            labels,
        )

    def test_resume_requires_the_environment_check(self) -> None:
        self.window._doctor_check_completed = False
        self.window._doctor_summary_status = ""

        with mock.patch("gui_qt.app.message_box_information") as info:
            self.window._on_resume_durable_sync()

        info.assert_called_once()
        self.assertEqual(self.runner.calls, [])

    def test_cancel_not_terminal_cancel_requested_is_reported_as_waiting(self) -> None:
        self.window.sync_translation_page.set_run_snapshot(snapshot(status="running"))
        with mock.patch("gui_qt.app.message_box_question", return_value="yes"):
            self.window._on_cancel_durable_sync()

        self._finish_step(
            envelope(
                "sync-cancel",
                status="cancel_requested",
                result=snapshot(status="cancel_requested", next_action="wait_cancel"),
            )
        )
        self.assertIn("等待", self.window._workflow_heading_text)
        self.assertTrue(self.window.sync_translation_page.cancel_btn.isEnabled())

    def test_cancel_button_confirms_then_runs_sync_cancel(self) -> None:
        self.window.sync_translation_page.set_run_snapshot(snapshot(status="running"))
        with mock.patch(
            "gui_qt.app.message_box_question",
            return_value="yes",
        ):
            self.window._on_cancel_durable_sync()

        self.assertEqual(len(self.runner.calls), 1)
        self.assertEqual(
            self.runner.calls[0][1],
            ["sync-cancel", RUN_ID, "--output", "json", "--non-interactive"],
        )

    def test_apply_button_runs_durable_apply(self) -> None:
        self.window.sync_translation_page.set_durable_preview(RUN_ID)
        with mock.patch(
            "gui_qt.app.message_box_question",
            return_value="yes",
        ):
            self.window._on_apply_sync_translation()

        self.assertEqual(len(self.runner.calls), 1)
        self.assertEqual(
            self.runner.calls[0][1],
            ["apply", RUN_ID, "--output", "json", "--non-interactive"],
        )

    def test_resume_completed_run_exposes_history_recovery(self) -> None:
        self.window._on_resume_durable_sync()
        self._finish_step(envelope(
            "sync-status", result=snapshot(status="completed", next_action="check"),
        ))
        QApplication.processEvents()
        self.assertEqual(
            self.runner.calls[-1][1],
            ["check", RUN_ID, "--output", "json", "--non-interactive"],
        )
        self._finish_step(envelope(
            "check", status="ready_with_warnings",
            result={"check": {
                "history_recovery_pending": True,
                "writeback_gate": {"decision": "deny", "can_apply": False},
            }},
        ))
        page = self.window.sync_translation_page
        self.assertTrue(page.apply_btn.isEnabled())
        self.assertEqual(page.apply_btn.text(), "继续更新历史库")
        with mock.patch("gui_qt.app.message_box_question", return_value="yes") as confirm:
            page.apply_btn.click()
        self.assertIn("继续更新历史库", confirm.call_args.args[1])
        self.assertEqual(
            self.runner.calls[-1][1],
            ["apply", RUN_ID, "--output", "json", "--non-interactive"],
        )

    def test_resume_already_applied_run_disables_writeback_and_recovery(self) -> None:
        page = self.window.sync_translation_page
        page.set_durable_preview(RUN_ID, history_recovery_pending=True)
        self.window._on_resume_durable_sync()
        self._finish_step(envelope(
            "sync-status", result=snapshot(status="completed", next_action="check"),
        ))
        QApplication.processEvents()
        self._finish_step(envelope(
            "check", status="already_applied",
            result={"check": {
                "check_status": "already_applied",
                "writeback_gate": {"decision": "deny", "can_apply": False},
            }},
        ))
        self.assertIn("写回完成", page.preview_status.text())
        self.assertFalse(page.apply_btn.isEnabled())
        self.assertFalse(page.history_recovery_pending)
        self.assertEqual(len(self.runner.calls), 2)

    def test_apply_without_checked_preview_is_refused(self) -> None:
        with mock.patch("gui_qt.app.message_box_information") as info:
            self.window._on_apply_sync_translation()

        info.assert_called_once()
        self.assertEqual(self.runner.calls, [])

    def test_kill_preserves_created_run_id_for_recovery_status_query(self) -> None:
        with mock.patch.object(
            self.window,
            "_durable_status_polling_supported",
            return_value=True,
        ):
            self.window._on_start_translation()
            self._finish_preflight()
            args = self.runner.calls[-1][1]
            self.assertEqual(args[0], "sync-start")
            Path(args[args.index("--run-id-file") + 1]).write_text(
                json.dumps({"run_id": RUN_ID}),
                encoding="utf-8",
            )

            self.window._on_kill()
            self.assertFalse(self.window._durable_status_poll_active)
            self.assertFalse(self.window._durable_status_poll_timer.isActive())
            self.assertEqual(self.runner.kill_calls, 1)

            self.window._on_finished(-1)
            QApplication.processEvents()

        self.assertIsNone(self.window._durable_status_identity_dir)
        self.assertEqual(len(self.runner.calls), 3)
        self.assertEqual(
            self.runner.calls[-1][1],
            ["sync-status", "--run-id", RUN_ID, "--output", "json", "--non-interactive"],
        )

    def test_runner_error_preserves_derived_run_id_for_recovery_status_query(self) -> None:
        derived_run_id = "sync-run-v1-derived"
        self.window.sync_translation_page.set_run_snapshot(
            snapshot(status="failed", next_action="derive")
        )
        with (
            mock.patch.object(
                self.window,
                "_durable_status_polling_supported",
                return_value=True,
            ),
            mock.patch.object(
                self.window, "_prompt_derive_options_from_preview", return_value={},
            ),
        ):
            self.window._on_derive_durable_sync()
            preview_env = cli_contract.success_envelope(
                "sync-derive",
                status="preview",
                result={"preview_only": True, "source_run_id": RUN_ID, "summary": {}, "outcome_unknown": {"count": 0}},
            )
            self._finish_derive_preview(json.dumps(preview_env, ensure_ascii=False), exit_code=0)
            args = self.runner.calls[1][1]
            Path(args[args.index("--run-id-file") + 1]).write_text(
                json.dumps({"run_id": derived_run_id}),
                encoding="utf-8",
            )

            self.window._on_runner_error("process crashed")
            self.assertFalse(self.window._durable_status_poll_active)
            self.window._on_finished(1)
            QApplication.processEvents()

        self.assertIsNone(self.window._durable_status_identity_dir)
        self.assertEqual(len(self.runner.calls), 3)
        self.assertEqual(
            self.runner.calls[2][1],
            ["sync-status", "--run-id", derived_run_id, "--output", "json", "--non-interactive"],
        )

    def test_sync_plan_preparation_progress_and_facts_do_not_clobber_active_run(self) -> None:
        from gui_qt.reports.p2_progress_adapters import sync_plan_preparation_progress_snapshot
        from gui_qt.reports.workflow_progress import (
            create_workflow_progress_state,
            update_workflow_progress_from_line,
        )
        from gui_qt.workflows.sync_translation_workflow import durable_sync_facts

        page = self.window.sync_translation_page
        page.set_run_preparing(project_key="C:/game/work", run_id="")
        page.set_workflow_progress(None)
        assert page._run_progress is not None
        self.assertEqual(page._run_progress.source, "durable_sync_preparing")

        state = create_workflow_progress_state("sync_plan_preparation")
        state = update_workflow_progress_from_line(
            "Sync plan phase: retrieving chunk=2/4 file=data/Map001.json query_elapsed=0.200s retrieve_elapsed=0.050s hits=2",
            state,
        )
        snap = sync_plan_preparation_progress_snapshot(state, project_key="C:/game/work")
        page.set_workflow_progress(snap)
        self.assertEqual(page._run_progress.source, "workflow_sync_plan_preparation")
        self.assertEqual(page.status_section.progress_bar.maximum(), 4)
        self.assertEqual(page.status_section.progress_bar.value(), 2)

        run_snap = snapshot(status="running")
        run_snap["plan_preparation"] = {
            "total_elapsed_seconds": 1.75,
            "stages": {
                "loading": {"elapsed_seconds": 0.8, "source_loads": 1, "history_loads": 0},
                "querying": {"elapsed_seconds": 0.6},
                "retrieving": {"elapsed_seconds": 0.25},
                "freezing": {"elapsed_seconds": 0.1},
            },
        }
        page.set_run_snapshot(run_snap, project_key="C:/game/work")
        # Late preparation progress must never overwrite an active run snapshot.
        page.set_workflow_progress(snap)
        self.assertEqual(page._run_progress.source, "durable_sync_snapshot")

        facts_text = "\n".join(durable_sync_facts(run_snap))
        self.assertIn("计划准备耗时", facts_text)
        self.assertIn("原文 1 次", facts_text)
        self.assertIn("历史 0 次", facts_text)


if __name__ == "__main__":
    unittest.main()
