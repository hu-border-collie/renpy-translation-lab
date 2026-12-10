"""Tests for semantic workbench/settings page boundaries (#588 Step 4)."""
from __future__ import annotations

import ast
from pathlib import Path
from unittest import mock
import unittest

from tests.support import gui_test_support

try:
    from PySide6.QtWidgets import QApplication

    from gui_qt.app import MainWindow
    from gui_qt.widgets.responsive_layout import ResponsiveActionPanel
    from gui_qt.workbench.batch_translation_page import BatchTranslationPage
    from gui_qt.workbench.context_library_page import ContextLibraryPage
    from gui_qt.workbench.keywords_page import KeywordsPage
    from gui_qt.workbench.revision_page import RevisionPage
    from gui_qt.workbench.sync_translation_page import SyncTranslationPage
except ImportError as exc:
    MainWindow = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


_REMOVED_HOST_ALIASES = (
    "context_library_panel",
    "context_rag_status_label",
    "context_source_index_status_label",
    "context_project_analysis_status_label",
    "context_bootstrap_rag_btn",
    "context_bootstrap_source_index_btn",
    "context_open_settings_btn",
    "translate_group_label",
)

_FORBIDDEN_PAGE_CHILD_ATTRS = frozenset(
    {
        "page_stack",
        "empty_state",
        "review_workspace",
        "start_btn",
        "resume_btn",
        "stop_btn",
        "merge_btn",
        "writeback_btn",
        "mode_label",
        "mode_combo",
        "bootstrap_rag_btn",
        "bootstrap_source_index_btn",
        "project_analysis_generate_btn",
        "open_settings_btn",
        "rag_status_label",
        "source_index_status_label",
        "project_analysis_status_label",
        "section_tabs",
        "_litellm_saved_key_status",
    }
)


@gui_test_support.skip_unless_gui(MainWindow is None, IMPORT_ERROR)
class WorkbenchPageBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_main_window_does_not_expose_removed_widget_aliases(self) -> None:
        win = MainWindow()
        win.show()
        self._app.processEvents()
        try:
            for attr in _REMOVED_HOST_ALIASES:
                self.assertFalse(
                    hasattr(win, attr),
                    f"Removed widget alias still exposed on MainWindow: {attr}",
                )
        finally:
            gui_test_support.close_main_window(win)
            win.deleteLater()
            self._app.processEvents()

    def test_workbench_pages_and_helpers_expose_semantic_methods(self) -> None:
        resources_dir = Path(__file__).resolve().parents[3] / "gui_qt" / "resources"

        batch_page = BatchTranslationPage()
        self.assertTrue(batch_page.is_showing_empty_state())
        batch_page.set_project_ready(True)
        self.assertFalse(batch_page.is_showing_empty_state())
        batch_page.apply_action_icons(resources_dir, dark=False)
        self.assertFalse(batch_page.buttons["start"].icon().isNull())

        sync_page = SyncTranslationPage()
        sync_page.set_stop_label("停止同步")
        self.assertEqual(sync_page.stop_btn.text(), "停止同步")
        sync_page.apply_action_icons(resources_dir, dark=False)
        self.assertFalse(sync_page.start_btn.icon().isNull())

        keywords_page = KeywordsPage()
        keywords_page.set_stop_label("停止提取")
        self.assertEqual(keywords_page.stop_btn.text(), "停止提取")
        keywords_page.set_engine_chrome(
            start_label="扫描标签候选",
            mode_selector_visible=False,
        )
        self.assertEqual(keywords_page.start_btn.text(), "扫描标签候选")
        self.assertTrue(keywords_page.mode_label.isHidden())
        self.assertTrue(keywords_page.mode_combo.isHidden())
        keywords_page.apply_action_icons(resources_dir, dark=False)
        self.assertFalse(keywords_page.start_btn.icon().isNull())

        revision_page = RevisionPage()
        revision_page.set_stop_label("停止订正")
        self.assertEqual(revision_page.stop_btn.text(), "停止订正")
        received: list[tuple[str, str]] = []
        revision_page.connect_proposal_ready(lambda p, c: received.append((p, c)))
        revision_page.review_workspace.proposal_ready.emit("prop.jsonl", "corpus.jsonl")
        self.assertEqual(received, [("prop.jsonl", "corpus.jsonl")])
        revision_page.apply_action_icons(resources_dir, dark=False)
        self.assertFalse(revision_page.start_btn.icon().isNull())

        context_page = ContextLibraryPage()
        texts = context_page.status_summary_texts()
        self.assertEqual(set(texts.keys()), {"rag", "source_index", "project_analysis"})
        self.assertTrue(all(isinstance(v, str) and v for v in texts.values()))
        context_page.apply_action_icons(resources_dir, dark=False)
        self.assertFalse(context_page.project_analysis_generate_btn.icon().isNull())

        panel = ResponsiveActionPanel()
        panel.set_translate_label("当前工作")
        self.assertEqual(panel.translate_label.text(), "当前工作")

    def test_settings_pages_expose_semantic_helpers(self) -> None:
        win = MainWindow()
        try:
            profiles_page = win._create_profiles_settings_page()
            changed: list[int] = []
            profiles_page.connect_section_changed(changed.append)
            profiles_page.section_tabs.setCurrentIndex(1)
            self.assertEqual(changed, [1])

            win._ensure_settings_page("litellm")
            litellm_page = win._litellm_page()
            self.assertIsNotNone(litellm_page)
            assert litellm_page is not None
            litellm_page._litellm_saved_key_status["openai"] = "cached"
            litellm_page.invalidate_saved_key_status("openai")
            self.assertNotIn("openai", litellm_page._litellm_saved_key_status)
            with mock.patch.object(litellm_page, "_refresh_litellm_version_label") as refresh_mock:
                litellm_page.refresh_version_label()
            refresh_mock.assert_called_once_with()
        finally:
            gui_test_support.close_main_window(win)
            win.deleteLater()

    def test_app_py_has_no_page_widget_aliases_or_child_accesses(self) -> None:
        app_path = Path(__file__).resolve().parents[3] / "gui_qt" / "app.py"
        tree = ast.parse(app_path.read_text(encoding="utf-8"))

        alias_assigns: list[str] = []
        child_accesses: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "self"
                        and target.attr in _REMOVED_HOST_ALIASES
                    ):
                        alias_assigns.append(f"self.{target.attr}@{node.lineno}")
            elif isinstance(node, ast.Attribute):
                is_self_attr = (
                    isinstance(node.value, ast.Name) and node.value.id == "self"
                )
                if not is_self_attr and node.attr in _FORBIDDEN_PAGE_CHILD_ATTRS:
                    child_accesses.append(f"{node.attr}@{node.lineno}")

        self.assertEqual(
            alias_assigns,
            [],
            f"gui_qt/app.py must not assign removed page widget aliases: {alias_assigns}",
        )
        self.assertEqual(
            child_accesses,
            [],
            f"gui_qt/app.py must use semantic page methods rather than accessing child widgets: {child_accesses}",
        )
