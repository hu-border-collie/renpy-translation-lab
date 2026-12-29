"""Independent construction tests for the #202 Phase D Advanced Settings page."""
from __future__ import annotations

import unittest

from gui_qt.settings.page_contract import SettingsIssue, SettingsPage
from gui_qt.settings.registry import ADVANCED_CONFIG_KEYS

try:
    from PySide6.QtWidgets import QApplication, QComboBox
except ImportError as exc:
    QApplication = None  # type: ignore[assignment,misc]
    QComboBox = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
    AdvancedSettingsPage = None  # type: ignore[misc,assignment]
else:
    IMPORT_ERROR = None
    from gui_qt.settings.advanced_page import AdvancedSettingsPage

from tests.support import gui_test_support


@gui_test_support.skip_unless_gui(AdvancedSettingsPage is None, IMPORT_ERROR)
class AdvancedSettingsPageContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.page = AdvancedSettingsPage()

    def tearDown(self) -> None:
        self.page.widget.deleteLater()
        self._app.processEvents()

    def test_page_satisfies_settings_protocol(self) -> None:
        self.assertIsInstance(self.page, SettingsPage)
        self.assertEqual(self.page.page_key, "advanced")
        self.assertEqual(self.page.nav_label, "高级")
        self.assertEqual(self.page.config_keys, ADVANCED_CONFIG_KEYS)
        self.assertIn("sync_chunk_size", self.page.config_keys)
        self.assertIn("sync_max_total_attempts_per_run", self.page.config_keys)
        self.assertIn("sync_max_elapsed_seconds", self.page.config_keys)
        self.assertIn("catalog_gemini_models", self.page.config_keys)
        self.assertIn("model_rotation_models", self.page.config_keys)
        self.assertNotIn("tl_subdir", self.page.config_keys)
        self.assertNotIn("sync_rag_enabled", self.page.config_keys)
        self.assertNotIn("game_root", self.page.config_keys)

    def test_load_collect_round_trip_owned_keys(self) -> None:
        self.page.load(
            {
                "sync_chunk_size": 42,
                "model_rotation_enabled": True,
                "catalog_gemini_models": ["gemini-experimental-foo"],
                "catalog_gemini_embedding_models": ["gemini-embedding-custom"],
            }
        )
        collected = self.page.collect()
        self.assertEqual(collected["sync_chunk_size"], 42)
        self.assertTrue(collected["model_rotation_enabled"])
        self.assertEqual(collected["catalog_gemini_models"], ["gemini-experimental-foo"])
        self.assertEqual(
            collected["catalog_gemini_embedding_models"],
            ["gemini-embedding-custom"],
        )
        self.assertEqual(set(collected), set(self.page.config_keys))

    def test_quality_policy_json_can_be_edited_and_collected(self) -> None:
        import json

        self.page.load({'batch_quality_gate': {
            'allowed_latin_tokens': ['Legacy'],
            'language_allowed_latin_tokens': ['Alice'],
            'typography_exempt_latin_tokens': [],
        }})
        widget = self.page.field_widgets['batch_quality_gate']
        value = json.loads(self.page.collect()['batch_quality_gate'])
        self.assertEqual(value['language_allowed_latin_tokens'], ['Alice'])
        value['typography_exempt_latin_tokens'] = ['Alice']
        widget.setPlainText(json.dumps(value, ensure_ascii=False))
        self.assertEqual(
            json.loads(self.page.collect()['batch_quality_gate']),
            value,
        )
        self.assertEqual(self.page.validate(), [])
        widget.setPlainText("[]")
        self.assertEqual(
            {issue.field_key for issue in self.page.validate()},
            {"batch_quality_gate"},
        )

    def test_reset_restores_last_loaded_baseline(self) -> None:
        self.page.load({"sync_chunk_size": 42})
        self.page.field_widgets["sync_chunk_size"].setValue(7)
        self.page.reset()
        self.assertEqual(self.page.collect()["sync_chunk_size"], 42)

    def test_restore_does_not_replace_baseline(self) -> None:
        self.page.load({"sync_chunk_size": 42})
        self.page.load({"sync_chunk_size": 7}, restore=True)
        self.assertEqual(self.page.collect()["sync_chunk_size"], 7)
        self.page.reset()
        self.assertEqual(self.page.collect()["sync_chunk_size"], 42)

    def test_focus_issue_targets_owned_widget(self) -> None:
        issue = SettingsIssue("advanced", "sync_chunk_size", "invalid")
        self.assertTrue(self.page.focus_issue(issue))

    def test_search_jump_and_clear_preserve_edits_and_focus(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from gui_qt.settings.advanced_page import ADVANCED_FIELDS

        self.page.widget.resize(700, 500)
        self.page.widget.show()
        self.page.field_widgets["sync_chunk_size"].setValue(73)
        edited = self.page.collect()
        field = next(f for f in ADVANCED_FIELDS if f.key == "sync_chunk_size")
        for query in (field.label, field.key, ".".join(field.path).upper()):
            self.page.search_edit.setText(query)
            self._app.processEvents()
            QTest.keyClick(self.page.search_edit, Qt.Key.Key_Return)
            self._app.processEvents()
            target = self.page.field_widgets[field.key]
            self.assertTrue(target.isVisible())
            self.assertTrue(target.hasFocus())
            self.assertEqual(self.page.collect(), edited)
        self.page.search_edit.setText("没有此设置-original-fixture")
        self._app.processEvents()
        self.assertFalse(self.page.next_match_btn.isEnabled())
        self.assertIn("没有", self.page.search_status.text())
        self.assertFalse(self.page.field_widgets[field.key].isVisible())
        # Validation navigation must reveal a field hidden by search.
        self.page.focus_issue(SettingsIssue("advanced", field.key, "invalid"))
        self._app.processEvents()
        self.assertTrue(self.page.field_widgets[field.key].isVisible())
        self.page.search_edit.setText("不存在")
        self.page.clear_search_btn.click()
        self.page.category_combo.setCurrentIndex(self.page.category_combo.findText(field.category))
        self._app.processEvents()
        self.assertTrue(any(self.page.field_widgets[f.key].hasFocus() for f in ADVANCED_FIELDS if f.category == field.category))
        self.assertEqual(self.page.collect(), edited)
        self.page.search_edit.setText("   ")
        self._app.processEvents()
        self.assertTrue(all(w.isVisible() for w in self.page.field_widgets.values()))
        # Return and Shift-free previous/next actions cycle independent matches.
        self.page.search_edit.setText("chunk_size")
        self.page.previous_match_btn.click()
        self._app.processEvents()
        previous = self._app.focusWidget()
        self.page.next_match_btn.click()
        self._app.processEvents()
        self.assertIsNot(previous, self._app.focusWidget())
        QTest.keyClick(self._app.focusWidget(), Qt.Key.Key_F, Qt.KeyboardModifier.ControlModifier)
        self._app.processEvents()
        self.assertTrue(self.page.search_edit.hasFocus())
        QTest.keyClick(self.page.search_edit, Qt.Key.Key_Escape)
        self._app.processEvents()
        self.assertEqual(self.page.search_edit.text(), "")
        self.page.search_edit.setText("catalog_gemini_models")
        self._app.processEvents()
        QTest.keyClick(self.page.search_edit, Qt.Key.Key_Return)
        self._app.processEvents()
        catalog = self.page.field_widgets["catalog_gemini_models"]
        self.assertTrue(catalog.isAncestorOf(self._app.focusWidget()))
        self.assertEqual(self.page.collect(), edited)
        self.page.reset()
        self.assertNotEqual(self.page.collect()[field.key], 73)

    def test_escape_clears_search_only_while_search_has_focus(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        self.page.widget.resize(700, 500)
        self.page.widget.show()
        self.page.widget.activateWindow()
        target = self.page.field_widgets["sync_chunk_size"]
        target.setValue(73)
        edited = self.page.collect()
        self.page.search_edit.setText("sync_chunk_size")
        target.setFocus()
        self._app.processEvents()
        self.assertTrue(target.hasFocus())

        QTest.keyClick(target, Qt.Key.Key_Escape)
        self._app.processEvents()
        self.assertEqual(self.page.search_edit.text(), "sync_chunk_size")
        self.assertEqual(self.page.collect(), edited)

        self.page.search_edit.setFocus()
        self._app.processEvents()
        self.assertTrue(self.page.search_edit.hasFocus())
        QTest.keyClick(self.page.search_edit, Qt.Key.Key_Escape)
        self._app.processEvents()
        self.assertEqual(self.page.search_edit.text(), "")
        self.assertEqual(self.page.collect(), edited)

    def test_set_task_running_disables_config_controls(self) -> None:
        widget = self.page.field_widgets["sync_chunk_size"]
        self.assertTrue(widget.isEnabled())
        self.page.set_task_running(True)
        self.assertFalse(widget.isEnabled())
        self.assertFalse(self.page.field_widgets["catalog_gemini_models"].isEnabled())
        self.page.set_task_running(False)
        self.assertTrue(widget.isEnabled())

    def test_rotation_checklist_tracks_enabled_toggle(self) -> None:
        enabled = self.page.field_widgets["model_rotation_enabled"]
        checklist = self.page.field_widgets["model_rotation_models"]
        enabled.setChecked(False)
        self.assertFalse(checklist.isEnabled())
        enabled.setChecked(True)
        self.assertTrue(checklist.isEnabled())
        self.page.set_task_running(True)
        self.assertFalse(checklist.isEnabled())
        self.page.set_task_running(False)
        self.assertTrue(checklist.isEnabled())

    def test_embedding_backend_uses_combo_and_invalid_values_preserve_raw_and_mark_errors(self) -> None:
        for key in ("sync_rag_embedding_backend", "batch_rag_embedding_backend"):
            combo = self.page.field_widgets[key]
            self.assertIsInstance(combo, QComboBox)
            self.assertEqual(
                [combo.itemData(i) for i in range(combo.count())],
                ["gemini", "openai_compatible"],
            )

        self.page.load(
            {
                "sync_chunk_size": "abc",
                "batch_temperature": 5.0,
                "api_key_rotation_enabled": "maybe",
                "sync_rag_embedding_backend": "vertex",
                "context_storage_game_dir_name": "",
                "batch_safety_settings": '[{"bad"',
                "model_rotation_models": ["unknown-model"],
            }
        )
        collected = self.page.collect()
        self.assertEqual(collected["sync_chunk_size"], "abc")
        self.assertEqual(collected["batch_temperature"], 5.0)
        self.assertEqual(collected["api_key_rotation_enabled"], "maybe")
        self.assertEqual(collected["sync_rag_embedding_backend"], "vertex")
        self.assertEqual(collected["context_storage_game_dir_name"], "")
        self.assertEqual(collected["batch_safety_settings"], '[{"bad"')
        self.assertEqual(collected["model_rotation_models"], ["unknown-model"])

        for key in (
            "sync_chunk_size",
            "batch_temperature",
            "api_key_rotation_enabled",
            "sync_rag_embedding_backend",
            "context_storage_game_dir_name",
            "batch_safety_settings",
            "model_rotation_models",
        ):
            self.assertTrue(self.page.error_labels[key].text(), msg=key)

        self.assertEqual(
            {issue.field_key for issue in self.page.validate()},
            {
                "sync_chunk_size",
                "batch_temperature",
                "api_key_rotation_enabled",
                "sync_rag_embedding_backend",
                "context_storage_game_dir_name",
                "batch_safety_settings",
                "model_rotation_models",
            },
        )

        # User edits repair each invalid value so collection reflects new edits.
        self.page.field_widgets["sync_chunk_size"].setValue(32)
        self.page.field_widgets["batch_temperature"].setValue(0.5)
        self.page.field_widgets["api_key_rotation_enabled"].setChecked(False)
        backend_combo = self.page.field_widgets["sync_rag_embedding_backend"]
        backend_combo.setCurrentIndex(backend_combo.findData("openai_compatible"))
        self.page.field_widgets["context_storage_game_dir_name"].setText("ctx_dir")
        self.page.field_widgets["batch_safety_settings"].setPlainText("[]")
        self.page.field_widgets["model_rotation_models"].item(0).setCheckState(
            self.page.field_widgets["model_rotation_models"].item(0).checkState().Checked
        )
        repaired = self.page.collect()
        self.assertEqual(repaired["sync_chunk_size"], 32)
        self.assertEqual(repaired["batch_temperature"], 0.5)
        self.assertFalse(repaired["api_key_rotation_enabled"])
        self.assertEqual(repaired["sync_rag_embedding_backend"], "openai_compatible")
        self.assertEqual(repaired["context_storage_game_dir_name"], "ctx_dir")
        self.assertEqual(repaired["batch_safety_settings"], "[]")
        self.assertEqual(
            repaired["model_rotation_models"],
            [self.page.field_widgets["model_rotation_models"].item(0).text()],
        )
        self.assertEqual(self.page.validate(), [])

    def test_explicit_null_int_and_single_string_rotation_models_preserve_runtime_semantics(self) -> None:
        from gui_qt.settings.settings_schema import read_advanced_settings

        self.page.load(
            read_advanced_settings({
                "sync": {"max_source_chars": None, "target_chars": 9000},
                "rotation": {"model": {"models": "gemini-3.1-flash-lite"}},
            })
        )
        collected = self.page.collect()
        self.assertEqual(collected["sync_max_source_chars"], 18000)
        self.assertEqual(self.page.error_labels["sync_max_source_chars"].text(), "")
        self.assertEqual(collected["model_rotation_models"], ["gemini-3.1-flash-lite"])
        self.assertEqual(self.page.error_labels["model_rotation_models"].text(), "")
        self.assertEqual(self.page.validate(), [])

        self.page.load({"api_key_rotation_enabled": "false"})
        self.assertIs(self.page.collect()["api_key_rotation_enabled"], False)
        self.assertEqual(self.page.validate(), [])

        self.page.load({"model_rotation_models": "unknown-model"})
        self.assertEqual(self.page.collect()["model_rotation_models"], "unknown-model")
        self.assertTrue(self.page.error_labels["model_rotation_models"].text())
        self.assertIn("model_rotation_models", {issue.field_key for issue in self.page.validate()})

    def test_invalid_catalog_list_stays_blocked_on_noop_actions_until_cleared_or_edited(self) -> None:
        self.page.load({"catalog_gemini_models": 123})
        editor = self.page.field_widgets["catalog_gemini_models"]
        entry = editor._catalog_entry
        add_btn = editor._catalog_add_btn
        remove_btn = editor._catalog_remove_btn
        clear_btn = editor._catalog_clear_invalid_btn

        self.assertFalse(clear_btn.isHidden())
        self.assertEqual(self.page.collect()["catalog_gemini_models"], 123)
        self.assertTrue(self.page.error_labels["catalog_gemini_models"].text())
        self.assertEqual(
            {issue.field_key for issue in self.page.validate()},
            {"catalog_gemini_models"},
        )

        # No-op actions (remove with no selection, add empty, add builtin) must NOT clear the block.
        remove_btn.click()
        self.assertEqual(self.page.collect()["catalog_gemini_models"], 123)
        self.assertIn("catalog_gemini_models", {issue.field_key for issue in self.page.validate()})

        entry.setText("")
        add_btn.click()
        self.assertEqual(self.page.collect()["catalog_gemini_models"], 123)

        entry.setText("gemini-3.1-flash-lite")
        add_btn.click()
        self.assertEqual(self.page.collect()["catalog_gemini_models"], 123)
        self.assertFalse(clear_btn.isHidden())

        # Explicit clear unblocks and clears error label.
        clear_btn.click()
        self.assertTrue(clear_btn.isHidden())
        self.assertEqual(self.page.collect()["catalog_gemini_models"], [])
        self.assertEqual(self.page.error_labels["catalog_gemini_models"].text(), "")
        self.assertEqual(self.page.validate(), [])

        # Adding a genuine custom model after loading invalid value also unblocks.
        self.page.load({"catalog_gemini_models": 123})
        self.assertFalse(clear_btn.isHidden())
        entry.setText("gemini-custom-extra")
        add_btn.click()
        self.assertTrue(clear_btn.isHidden())
        self.assertEqual(self.page.collect()["catalog_gemini_models"], ["gemini-custom-extra"])
        self.assertEqual(self.page.error_labels["catalog_gemini_models"].text(), "")
        self.assertEqual(self.page.validate(), [])

    def test_engine_filter_hides_unsupported_categories_and_toggles_all(self) -> None:
        self.page.widget.show()
        self._app.processEvents()

        # Ren'Py shows all categories and hides engine_notice.
        self.assertTrue(self.page.engine_notice.isHidden())
        self.assertFalse(self.page._groups["订正"].isHidden())
        self.assertFalse(self.page._groups["项目分析"].isHidden())
        self.assertFalse(self.page._groups["同步剧情记忆"].isHidden())

        # Save a value in a category that will be hidden under MV/SugarCube.
        self.page.load({"batch_project_analysis_max_brief_chars": 1234})

        # MV hides unsupported categories (订正, 项目分析, 最终审校, 剧情记忆) while keeping RAG/原文索引.
        self.page.set_engine("rpgmaker_mv")
        self.assertFalse(self.page.engine_notice.isHidden())
        self.assertIn("RPG Maker MV", self.page.engine_notice.title())
        self.assertEqual(self.page.engine_notice.action_button.text(), "显示全部参数")
        self.assertFalse(self.page._groups["翻译吞吐"].isHidden())
        self.assertFalse(self.page._groups["同步 RAG"].isHidden())
        self.assertFalse(self.page._groups["原文索引"].isHidden())
        self.assertTrue(self.page._groups["订正"].isHidden())
        self.assertTrue(self.page._groups["项目分析"].isHidden())
        self.assertTrue(self.page._groups["最终审校"].isHidden())
        self.assertTrue(self.page._groups["同步剧情记忆"].isHidden())
        mv_categories = [
            self.page.category_combo.itemData(i)
            for i in range(1, self.page.category_combo.count())
        ]
        self.assertIn("同步 RAG", mv_categories)
        self.assertNotIn("项目分析", mv_categories)
        self.assertEqual(self.page.collect()["batch_project_analysis_max_brief_chars"], 1234)

        # Toggle button reveals all categories, and clicking again re-filters.
        self.page.engine_notice.action_button.click()
        self.assertFalse(self.page._groups["项目分析"].isHidden())
        self.assertEqual(self.page.engine_notice.action_button.text(), "仅显示当前引擎")
        self.page.engine_notice.action_button.click()
        self.assertTrue(self.page._groups["项目分析"].isHidden())
        self.assertEqual(self.page.engine_notice.action_button.text(), "显示全部参数")

        # SugarCube hides RAG, 原文索引, 关键词提取, 订正, 项目分析, 最终审校, 剧情记忆.
        self.page.set_engine("sugarcube")
        self.assertFalse(self.page.engine_notice.isHidden())
        self.assertIn("SugarCube", self.page.engine_notice.title())
        self.assertFalse(self.page._groups["翻译吞吐"].isHidden())
        self.assertFalse(self.page._groups["术语与风格"].isHidden())
        self.assertTrue(self.page._groups["同步 RAG"].isHidden())
        self.assertTrue(self.page._groups["原文索引"].isHidden())
        self.assertTrue(self.page._groups["关键词提取"].isHidden())

        # focus_issue on a hidden field reveals it so validation/jump works.
        self.assertTrue(
            self.page.focus_issue(
                SettingsIssue("advanced", "batch_project_analysis_max_brief_chars", "invalid")
            )
        )
        self.assertFalse(self.page._groups["项目分析"].isHidden())

        # Switching back to Ren'Py hides the notice and restores all categories.
        self.page.set_engine("renpy")
        self.assertTrue(self.page.engine_notice.isHidden())
        self.assertFalse(self.page._groups["同步剧情记忆"].isHidden())


if __name__ == "__main__":
    unittest.main()
