"""Tests for the unified GUI progress display contract and shared renderer (#P0)."""
from __future__ import annotations

import os
from pathlib import Path
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication, QLabel, QProgressBar

    from gui_qt.workbench.task_controls import TaskStatusSection
except ImportError as exc:
    QApplication = None  # type: ignore[assignment,misc]
    QLabel = None  # type: ignore[assignment,misc]
    QProgressBar = None  # type: ignore[assignment,misc]
    TaskStatusSection = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

from gui_qt.appearance.theme_helpers import load_theme_stylesheet
from gui_qt.reports.progress_display import (
    ETA_ALLOWED_STATUSES,
    PROGRESS_LIFECYCLE_STATUSES,
    ProgressCounter,
    ProgressIdentity,
    ProgressMetric,
    ProgressStage,
    UnifiedProgressSnapshot,
    coerce_progress_snapshot,
    format_progress_accessible_name,
    format_progress_bar_text,
    format_progress_fact_lines,
    format_progress_metric_line,
    is_indeterminate_progress,
    matches_progress_identity,
    progress_bar_range_and_value,
    progress_visual_state,
)
from gui_qt.reports.workflow_progress import (
    WorkflowProgressState,
    create_workflow_progress_state,
    update_workflow_progress_from_line,
)
from gui_qt.widgets.progress_renderer import apply_progress_to_widgets
from tests.fixtures.progress_events import (
    FULLY_RESTORED_KEYWORD_STDERR_SEQUENCE,
    PARTIAL_COMPLETION_WITH_UNKNOWN_SNAPSHOT,
    REMOTE_WAITING_SNAPSHOT,
    RESUMED_KEYWORD_STDERR_SEQUENCE,
    STALE_LATE_EVENT_SNAPSHOT,
    UNKNOWN_TO_DETERMINATE_SCAN_SNAPSHOTS,
)
from tests.support import gui_test_support


class GuiProgressDisplayContractTests(unittest.TestCase):
    def test_unknown_total_uses_busy_range_without_zero_over_zero_percent(self) -> None:
        scan = UNKNOWN_TO_DETERMINATE_SCAN_SNAPSHOTS[0]
        self.assertTrue(is_indeterminate_progress(scan))
        self.assertEqual(progress_bar_range_and_value(scan), (0, 0, 0))
        text = format_progress_bar_text(scan)
        self.assertIn("阶段 1/2", text)
        self.assertIn("正在统计，已发现 12 个文件", text)
        self.assertNotIn("0/0", text)
        self.assertNotIn("约剩", text)

        determinate = UNKNOWN_TO_DETERMINATE_SCAN_SNAPSHOTS[1]
        self.assertFalse(is_indeterminate_progress(determinate))
        self.assertEqual(progress_bar_range_and_value(determinate), (0, 20, 6))
        det_text = format_progress_bar_text(determinate)
        self.assertIn("阶段 2/2", det_text)
        self.assertIn("6/20 个文件（30.0%）", det_text)
        self.assertIn("约剩 14 秒", det_text)

    def test_unknown_metric_value_renders_as_unknown_not_zero(self) -> None:
        line = format_progress_metric_line(
            ProgressMetric(category="unknown", label="项目总体覆盖", value=None, unit="%")
        )
        self.assertEqual(line, "项目总体覆盖：未知%")
        self.assertNotIn("0%", line)

        counter_snapshot = UnifiedProgressSnapshot(
            status="running",
            primary=ProgressCounter(label="已处理", current=None, total=10, unit="个"),
        )
        text = format_progress_bar_text(counter_snapshot)
        self.assertEqual(text, "已处理 未知/10 个")
        self.assertNotIn("0/10", text)

    def test_eta_suppressed_outside_active_running_status(self) -> None:
        for status in PROGRESS_LIFECYCLE_STATUSES:
            snapshot = UnifiedProgressSnapshot(
                status=status,
                primary=ProgressCounter(label="已处理", current=4, total=10, unit="块"),
                eta_seconds=30,
            )
            text = format_progress_bar_text(snapshot)
            if status in ETA_ALLOWED_STATUSES:
                self.assertIn("约剩 30 秒", text, msg=status)
            else:
                self.assertNotIn("约剩", text, msg=status)

        self.assertNotIn("约剩", format_progress_bar_text(REMOTE_WAITING_SNAPSHOT))
        self.assertNotIn("约剩", format_progress_bar_text(PARTIAL_COMPLETION_WITH_UNKNOWN_SNAPSHOT))

    def test_partial_completion_keeps_warning_state_and_non_success_wording(self) -> None:
        snap = PARTIAL_COMPLETION_WITH_UNKNOWN_SNAPSHOT
        self.assertEqual(progress_visual_state(snap), "partial")
        self.assertNotEqual(progress_visual_state(snap), "completed")
        acc_name = format_progress_accessible_name(snap)
        self.assertIn("部分完成", acc_name)
        self.assertNotIn("全部完成", acc_name)
        facts = format_progress_fact_lines(snap)
        joined = "\n".join(facts)
        self.assertIn("失败项：5 条", joined)
        self.assertIn("结果未知：3 条", joined)
        self.assertIn("项目总体覆盖：未知%", joined)
        self.assertIn("下一步：核对失败项或使用「复用结果新建任务」", facts[-1])

    def test_identity_matching_rejects_stale_project_run_attempt_or_stage(self) -> None:
        native_project = os.path.join("fixture-game", "work")
        expected = ProgressIdentity(
            project_key=native_project,
            task_kind="sync_translation",
            run_id="sync-run-1",
            attempt_id="attempt-1",
            stage_key="execute",
        )
        self.assertTrue(
            matches_progress_identity(
                expected,
                ProgressIdentity(
                    project_key=os.path.join("fixture-game", "sub", "..", "work") + os.sep,
                    task_kind="sync_translation",
                    run_id="sync-run-1",
                    attempt_id="attempt-1",
                    stage_key="execute",
                ),
            )
        )
        if os.name == "nt":
            win_expected = ProgressIdentity(
                project_key=r"C:\FixtureGame\work",
                task_kind="sync_translation",
                run_id="sync-run-1",
                attempt_id="attempt-1",
                stage_key="execute",
            )
            self.assertTrue(
                matches_progress_identity(
                    win_expected,
                    ProgressIdentity(
                        project_key="c:/fixturegame/work/",
                        task_kind="sync_translation",
                        run_id="sync-run-1",
                        attempt_id="attempt-1",
                        stage_key="execute",
                    ),
                )
            )
        for bad in (
            STALE_LATE_EVENT_SNAPSHOT.identity,
            ProgressIdentity(
                project_key=native_project,
                task_kind="sync_translation",
                run_id="sync-run-1",
                attempt_id="attempt-2",
                stage_key="execute",
            ),
            ProgressIdentity(
                project_key=native_project,
                task_kind="sync_translation",
                run_id="sync-run-1",
                attempt_id="attempt-1",
                stage_key="check",
            ),
        ):
            self.assertFalse(matches_progress_identity(expected, bad))

    def test_coerce_preserves_legacy_workflow_progress_state_shape(self) -> None:
        state = create_workflow_progress_state("sync_keywords")
        for line in RESUMED_KEYWORD_STDERR_SEQUENCE:
            state = update_workflow_progress_from_line(line, state)
        snap = coerce_progress_snapshot(state)
        self.assertIsNotNone(snap)
        assert snap is not None
        self.assertEqual(progress_bar_range_and_value(snap), (0, 113, 1))
        self.assertEqual(format_progress_bar_text(snap), state.label)
        self.assertEqual(format_progress_accessible_name(snap), state.label)
        self.assertEqual(format_progress_fact_lines(snap), list(state.facts))


@gui_test_support.skip_unless_gui(QApplication is None, IMPORT_ERROR)
class GuiProgressRendererWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_task_page_and_host_widgets_render_identically_for_same_sequences(self) -> None:
        section = TaskStatusSection()
        host_label = QLabel("")
        host_bar = QProgressBar()
        host_bar.setTextVisible(False)
        host_facts = QLabel("")

        # 1) Legacy WorkflowProgressState sequence (resumed keywords + full restore).
        for seq in (RESUMED_KEYWORD_STDERR_SEQUENCE, FULLY_RESTORED_KEYWORD_STDERR_SEQUENCE):
            state: WorkflowProgressState | None = create_workflow_progress_state("sync_keywords")
            for line in seq:
                state = update_workflow_progress_from_line(line, state)
                section.set_progress(state)
                if state is not None:
                    section.set_facts(list(state.facts))
                apply_progress_to_widgets(
                    host_bar,
                    state,
                    label_widget=host_label,
                    facts_widget=host_facts,
                )
                self.assertEqual(
                    (section.progress_bar.minimum(), section.progress_bar.maximum(), section.progress_bar.value()),
                    (host_bar.minimum(), host_bar.maximum(), host_bar.value()),
                )
                self.assertEqual(section.progress_label.text(), host_label.text())
                self.assertEqual(section.progress_bar.format(), host_bar.format())
                self.assertEqual(section.progress_bar.accessibleName(), host_bar.accessibleName())
                self.assertEqual(
                    section.progress_bar.property("progressState"),
                    host_bar.property("progressState"),
                )
                self.assertEqual(section.facts_label.text(), host_facts.text())

        # 2) Rich UnifiedProgressSnapshot sequence.
        for snap in (
            *UNKNOWN_TO_DETERMINATE_SCAN_SNAPSHOTS,
            REMOTE_WAITING_SNAPSHOT,
            PARTIAL_COMPLETION_WITH_UNKNOWN_SNAPSHOT,
        ):
            section.set_progress(snap)
            section.set_facts(format_progress_fact_lines(snap))
            apply_progress_to_widgets(
                host_bar,
                snap,
                label_widget=host_label,
                facts_widget=host_facts,
            )
            self.assertEqual(
                (
                    section.progress_bar.minimum(),
                    section.progress_bar.maximum(),
                    section.progress_bar.value(),
                ),
                (host_bar.minimum(), host_bar.maximum(), host_bar.value()),
            )
            self.assertEqual(section.progress_label.text(), host_label.text())
            self.assertEqual(section.progress_bar.accessibleName(), host_bar.accessibleName())
            self.assertEqual(
                section.progress_bar.property("progressState"),
                host_bar.property("progressState"),
            )
            self.assertEqual(section.facts_label.text(), host_facts.text())

    def test_identity_guard_ignores_stale_event_without_overwriting_active_bar(self) -> None:
        bar = QProgressBar()
        label = QLabel("")
        facts = QLabel("")
        active = UNKNOWN_TO_DETERMINATE_SCAN_SNAPSHOTS[1]
        apply_progress_to_widgets(bar, active, label_widget=label, facts_widget=facts)

        ignored = apply_progress_to_widgets(
            bar,
            STALE_LATE_EVENT_SNAPSHOT,
            label_widget=label,
            facts_widget=facts,
            expected_identity=active.identity,
        )
        self.assertIsNone(ignored)
        self.assertEqual(bar.value(), 6)
        self.assertEqual(bar.maximum(), 20)
        self.assertIn("6/20 个文件", label.text())

    def test_narrow_width_wraps_progress_label_without_dropping_counts(self) -> None:
        section = TaskStatusSection()
        section.resize(300, 220)
        section.set_progress(PARTIAL_COMPLETION_WITH_UNKNOWN_SNAPSHOT)
        section.set_facts(format_progress_fact_lines(PARTIAL_COMPLETION_WITH_UNKNOWN_SNAPSHOT))
        section.show()
        self._app.processEvents()
        self.assertTrue(section.progress_label.wordWrap())
        self.assertIn("100/100 条", section.progress_label.text())
        self.assertFalse(section.progress_bar.isTextVisible())
        self.assertLessEqual(section.progress_label.width(), 300)
        section.close()

    def test_theme_qss_compiles_cleanly_for_semantic_progress_states(self) -> None:
        resources_dir = Path(__file__).resolve().parents[3] / "gui_qt" / "resources"
        for theme in ("light", "dark"):
            with self.subTest(theme=theme):
                stylesheet = load_theme_stylesheet(resources_dir, theme)
                self.assertIn('progressState="partial"', stylesheet)
                self.assertIn('progressState="completed"', stylesheet)
                self.assertIn('progressState="failed"', stylesheet)
                self.assertNotIn("${", stylesheet)


if __name__ == "__main__":
    unittest.main()
