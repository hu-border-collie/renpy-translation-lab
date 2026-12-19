"""Accessibility contract tests for workbench widgets and dialogs (#707)."""
from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication

    from gui_qt.dialogs.api_key_dialog import ApiKeyDialog
    from gui_qt.dialogs.apply_failure_dialog import ApplyFailureDialog
    from gui_qt.dialogs.check_issues_dialog import CheckIssuesDialog
    from gui_qt.dialogs.custom_provider_dialog import CustomLiteLLMProviderDialog
    from gui_qt.dialogs.final_review_dialog import FinalReviewFindingsDialog
    from gui_qt.dialogs.revision_selection_dialog import RevisionProposalSelectionDialog
    from gui_qt.reports.apply_failure_report import ApplyFailureReportView
    from gui_qt.reports.check_failures_report import CheckIssuesReport
    from gui_qt.workbench.keywords_page import KeywordsPage
    from gui_qt.workbench.review_workspace import ReviewWorkspaceWidget
    from gui_qt.workbench.revision_page import RevisionPage
    from gui_qt.workbench.translation_page import TranslationTargetSection
except ImportError as exc:
    QApplication = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

from tests.support import gui_test_support


@gui_test_support.skip_unless_gui(QApplication is None, IMPORT_ERROR)
class WorkbenchAndDialogAccessibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_workbench_widgets_expose_accessible_names(self) -> None:
        target = TranslationTargetSection()
        self.assertTrue(target.profile_combo.accessibleName())
        self.assertTrue(target.strategy_combo.accessibleName())
        target.deleteLater()

        keywords = KeywordsPage()
        self.assertTrue(keywords.accessibleName())
        self.assertTrue(keywords.mode_combo.accessibleName())
        keywords.deleteLater()

        revision = RevisionPage()
        self.assertTrue(revision.accessibleName())
        self.assertTrue(revision.mode_combo.accessibleName())
        revision.deleteLater()

        review = ReviewWorkspaceWidget()
        for widget in (
            review.file_filter,
            review.lifecycle_filter,
            review.findings_filter,
            review.severity_filter,
            review.speaker_filter,
            review.query_filter,
            review.table,
            review.details,
            review.proposed,
            review.reason,
            review.reviewer,
            review.note,
        ):
            self.assertTrue(widget.accessibleName(), msg=widget.objectName())
        review.deleteLater()

    def test_representative_dialogs_expose_accessible_names(self) -> None:
        api = ApiKeyDialog(None, keys=[], title="测试密钥", active_index=0)
        self.assertTrue(api.accessibleName())
        self.assertTrue(api.key_list.accessibleName())
        self.assertTrue(api.new_key_edit.accessibleName())
        api.deleteLater()

        custom = CustomLiteLLMProviderDialog(None)
        self.assertTrue(custom.accessibleName())
        self.assertTrue(custom.id_edit.accessibleName())
        self.assertTrue(custom.base_url_edit.accessibleName())
        custom.deleteLater()

        failure_report = ApplyFailureReportView(
            status="blocked",
            heading="失败",
            message="说明",
            report_path="",
            failures_path="",
            reason_code="unsafe_check_status",
            facts=[],
            detail_lines=["详情"],
            failure_item_count=0,
        )
        failure = ApplyFailureDialog(None, report=failure_report)
        self.assertTrue(failure.accessibleName())
        self.assertTrue(failure.detail_view.accessibleName())
        failure.deleteLater()

        check_report = CheckIssuesReport(
            status="warn",
            heading="警告",
            message="说明",
            report_path="",
            safety_level="warning",
            category_counts={},
            reason_groups=[],
            items=[],
            omitted_item_count=0,
            facts=[],
            detail_lines=["明细"],
        )
        check = CheckIssuesDialog(None, report=check_report)
        self.assertTrue(check.accessibleName())
        self.assertTrue(check.detail_view.accessibleName())
        check.deleteLater()

        final = FinalReviewFindingsDialog([])
        self.assertTrue(final.accessibleName())
        self.assertTrue(final.table.accessibleName())
        final.deleteLater()

        from quality_review import revision_selection

        stage: dict[str, object] = {
            "kind": revision_selection.STAGED_SELECTION_KIND,
            "schema_version": revision_selection.STAGED_SELECTION_SCHEMA_VERSION,
            "session": {"operation_identity": "a11y-test-session"},
            "candidates": [],
        }
        stage["staged_selection_digest"] = revision_selection.canonical_digest(
            revision_selection._stage_payload(stage)
        )
        revision = RevisionProposalSelectionDialog(stage)
        self.assertTrue(revision.accessibleName())
        self.assertTrue(revision.table.accessibleName())
        self.assertTrue(revision.reason_combo.accessibleName())
        revision.deleteLater()


if __name__ == "__main__":
    unittest.main()
