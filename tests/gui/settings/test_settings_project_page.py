"""Independent construction tests for the #202 Phase D Project Settings page."""
from __future__ import annotations

import json
import unittest

from gui_qt.settings.page_contract import SettingsIssue, SettingsPage, SettingsPageActions
from gui_qt.settings.registry import PROJECT_CONFIG_KEYS

try:
    from PySide6.QtWidgets import QApplication, QComboBox
except ImportError as exc:
    QApplication = None  # type: ignore[assignment,misc]
    QComboBox = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
    ProjectSettingsPage = None  # type: ignore[misc,assignment]
else:
    IMPORT_ERROR = None
    from gui_qt.settings.project_page import ProjectSettingsPage

from tests.support import gui_test_support


@gui_test_support.skip_unless_gui(ProjectSettingsPage is None, IMPORT_ERROR)
class ProjectSettingsPageContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.page = ProjectSettingsPage()

    def tearDown(self) -> None:
        self.page.widget.deleteLater()
        self._app.processEvents()

    def test_page_satisfies_settings_protocol(self) -> None:
        self.assertIsInstance(self.page, SettingsPage)
        self.assertEqual(self.page.page_key, "project")
        self.assertEqual(self.page.nav_label, "项目")
        self.assertEqual(self.page.config_keys, PROJECT_CONFIG_KEYS)
        self.assertIn("tl_subdir", self.page.config_keys)
        self.assertIn("prepare_enabled", self.page.config_keys)
        self.assertNotIn("game_root", self.page.config_keys)

    def test_load_collect_round_trip_owned_keys(self) -> None:
        self.page.load(
            {
                "tl_subdir": "game/tl/custom",
                "glossary_file": "terms.json",
                "prepare_enabled": False,
                "include_files": ["script.rpy", "options.rpy"],
            }
        )
        collected = self.page.collect()
        self.assertEqual(collected["tl_subdir"], "game/tl/custom")
        self.assertEqual(collected["glossary_file"], "terms.json")
        self.assertFalse(collected["prepare_enabled"])
        self.assertEqual(collected["include_files"], "script.rpy\noptions.rpy")
        self.assertEqual(set(collected), set(self.page.config_keys))

    def test_reset_restores_last_loaded_baseline(self) -> None:
        self.page.load({"tl_subdir": "game/tl/saved"})
        self.page.field_widgets["tl_subdir"].setText("game/tl/dirty")
        self.page.reset()
        self.assertEqual(self.page.collect()["tl_subdir"], "game/tl/saved")

    def test_path_filters_round_trip_literal_paths_and_allow_multiple_entries(self) -> None:
        from gui_qt.settings.settings_schema import apply_advanced_settings, read_advanced_settings

        config = {"include_files": "story,extra.rpy", "include_prefixes": ["[chapter]/", "bonus,part/"]}
        self.page.load(read_advanced_settings(config))
        self.assertEqual(json.loads(self.page.collect()["include_files"]), ["story,extra.rpy"])
        self.assertEqual(self.page.validate(), [])
        original = dict(config)
        apply_advanced_settings(config, dict(self.page.collect()))
        self.assertEqual(config, original)

        self.page.field_widgets["include_files"].setPlainText('["story,extra.rpy", "ending.rpy"]')
        self.page.field_widgets["include_prefixes"].setPlainText('["[chapter]/", "new,part/"]')
        self.assertEqual(self.page.validate(), [])
        apply_advanced_settings(config, dict(self.page.collect()))
        self.assertEqual(config["include_files"], ["story,extra.rpy", "ending.rpy"])
        self.assertEqual(config["include_prefixes"], ["[chapter]/", "new,part/"])

    def test_focus_issue_targets_owned_widget(self) -> None:
        issue = SettingsIssue("project", "glossary_file", "missing")
        self.assertTrue(self.page.focus_issue(issue))

    def test_set_task_running_disables_config_fields(self) -> None:
        widget = self.page.field_widgets["tl_subdir"]
        self.assertTrue(widget.isEnabled())
        self.page.set_task_running(True)
        self.assertFalse(widget.isEnabled())
        self.assertFalse(self.page._prepare_renpy_sdk_browse_btn.isEnabled())
        self.assertTrue(self.page.settings_go_workspace_btn.isEnabled())
        self.page.set_task_running(False)
        self.assertTrue(widget.isEnabled())

    def test_navigate_goes_through_injected_callback(self) -> None:
        calls: list[str] = []
        self.page.set_action_callbacks(
            SettingsPageActions(navigate=lambda key: calls.append(key))
        )
        self.page.settings_go_workspace_btn.click()
        self.assertEqual(calls, ["workspace"])

    def test_game_root_display_is_not_a_config_key(self) -> None:
        self.page.set_game_root_display("/tmp/work")
        self.assertEqual(self.page.settings_project_root_value.text(), "/tmp/work")
        self.assertNotIn("game_root", self.page.collect())

    def test_engine_uses_combo_and_preserves_invalid_values_with_error_labels(self) -> None:
        engine_widget = self.page.field_widgets["engine"]
        self.assertIsInstance(engine_widget, QComboBox)
        self.assertEqual(
            [engine_widget.itemData(i) for i in range(engine_widget.count())],
            ["renpy", "rpgmaker_mv", "sugarcube"],
        )

        self.page.load({"engine": "godot", "mv_display_fields": ["database"]})
        self.assertEqual(self.page.collect()["engine"], "godot")
        self.assertEqual(self.page.collect()["mv_display_fields"], ["database"])
        self.assertIn("renpy 或 rpgmaker_mv", self.page.error_labels["engine"].text())
        self.assertIn("system_terms", self.page.error_labels["mv_display_fields"].text())
        self.assertEqual(
            {issue.field_key for issue in self.page.validate()},
            {"engine", "mv_display_fields"},
        )

        engine_widget.setCurrentIndex(engine_widget.findData("rpgmaker_mv"))
        self.page.field_widgets["mv_display_fields"].setPlainText("system_terms")
        self.assertEqual(self.page.collect()["engine"], "rpgmaker_mv")
        self.assertEqual(self.page.collect()["mv_display_fields"], "system_terms")
        self.assertEqual(self.page.validate(), [])

        engine_widget.setCurrentIndex(engine_widget.findData("sugarcube"))
        self.assertEqual(self.page.collect()["engine"], "sugarcube")
        self.assertEqual(self.page.validate(), [])

    def test_sugarcube_request_grouping_defaults_to_file_order_and_allows_scene(self) -> None:
        key = "sugarcube_request_grouping"
        widget = self.page.field_widgets[key]
        self.assertIsInstance(widget, QComboBox)
        self.page.load({"engine": "sugarcube"})
        self.assertEqual(widget.currentText(), "文件顺序")
        self.assertEqual(self.page.collect()[key], "file_order")
        widget.setCurrentIndex(widget.findData("scene"))
        self.assertEqual(widget.currentText(), "场景分组")
        self.assertEqual(self.page.collect()[key], "scene")
        self.assertEqual(self.page.validate(), [])


    def test_builtin_ui_is_optional_and_uses_the_runtime_boolean_contract(self) -> None:
        from gui_qt.settings.settings_schema import apply_advanced_settings, read_advanced_settings

        key = "sugarcube_localize_builtin_ui"
        config = {"engine": "sugarcube"}
        self.page.load(read_advanced_settings(config))
        self.assertFalse(self.page.field_widgets[key].isChecked())
        self.page.field_widgets[key].setChecked(True)
        self.assertEqual(self.page.validate(), [])
        apply_advanced_settings(config, dict(self.page.collect()))
        self.assertIs(config["sugarcube"]["localize_builtin_ui"], True)
        self.page.load(read_advanced_settings(config))
        self.assertTrue(self.page.field_widgets[key].isChecked())

    def test_sugarcube_run_budget_settings_round_trip(self) -> None:
        from gui_qt.settings.settings_schema import apply_advanced_settings, read_advanced_settings

        config = {"engine": "sugarcube"}
        self.page.load(read_advanced_settings(config))
        attempts = self.page.field_widgets["sugarcube_max_total_attempts_per_run"]
        elapsed = self.page.field_widgets["sugarcube_max_elapsed_seconds"]
        concurrency = self.page.field_widgets["sugarcube_max_in_flight"]
        glossary_budget = self.page.field_widgets["sugarcube_glossary_input_budget"]
        macro_budget = self.page.field_widgets["sugarcube_macro_setting_input_budget"]
        self.assertEqual((attempts.value(), elapsed.value(), concurrency.value()), (100, 3600, 1))
        self.assertEqual(glossary_budget.value(), 512)
        self.assertEqual(macro_budget.value(), 512)
        attempts.setValue(2582)
        elapsed.setValue(36000)
        concurrency.setValue(3)
        glossary_budget.setValue(0)
        macro_budget.setValue(800)
        apply_advanced_settings(config, dict(self.page.collect()))
        self.assertEqual(config["sugarcube"], {
            "max_total_attempts_per_run": 2582, "max_elapsed_seconds": 36000, "max_in_flight": 3,
            "glossary_input_budget": 0,
            "macro_setting_input_budget": 800,
        })
        self.page.load(read_advanced_settings(config))
        self.assertEqual((attempts.value(), elapsed.value(), concurrency.value()), (2582, 36000, 3))
        self.assertEqual(glossary_budget.value(), 0)
        self.assertEqual(macro_budget.value(), 800)

    def test_sugarcube_confirmed_wiki_literals_file_round_trips(self) -> None:
        from gui_qt.settings.settings_schema import apply_advanced_settings, read_advanced_settings

        key = 'sugarcube_confirmed_wiki_literals_file'
        path = 'translation_context/confirmed_wiki_literals.json'
        config = {'engine': 'sugarcube'}
        self.page.load(read_advanced_settings(config))
        self.assertEqual(self.page.collect()[key], '')
        self.page.field_widgets[key].setText(path)
        self.assertEqual(self.page.validate(), [])
        apply_advanced_settings(config, dict(self.page.collect()))
        self.assertEqual(config['sugarcube']['confirmed_wiki_literals_file'], path)
        self.page.load(read_advanced_settings(config))
        self.assertEqual(self.page.collect()[key], path)

    def test_sugarcube_codex_passages_round_trip(self) -> None:
        from gui_qt.settings.settings_schema import apply_advanced_settings, read_advanced_settings

        index_key = 'sugarcube_codex_index_passages'
        entry_key = 'sugarcube_codex_entry_passages'
        config = {'engine': 'sugarcube'}
        self.page.load(read_advanced_settings(config))
        self.assertEqual(self.page.collect()[index_key], '')
        self.assertEqual(self.page.collect()[entry_key], '')
        self.page.field_widgets[index_key].setPlainText('Codex_Index\nGlossary_Index')
        self.page.field_widgets[entry_key].setPlainText('Codex_Trials')
        self.assertEqual(self.page.validate(), [])
        apply_advanced_settings(config, dict(self.page.collect()))
        self.assertEqual(config['sugarcube']['codex_index_passages'], ['Codex_Index', 'Glossary_Index'])
        self.assertEqual(config['sugarcube']['codex_entry_passages'], ['Codex_Trials'])
        self.page.load(read_advanced_settings(config))
        self.assertEqual(self.page.collect()[index_key], 'Codex_Index\nGlossary_Index')
        self.assertEqual(self.page.collect()[entry_key], 'Codex_Trials')

    def test_explicit_null_engine_preserves_none_and_blocks_until_selected(self) -> None:
        self.page.load({"engine": None})
        self.assertIsNone(self.page.collect()["engine"])
        self.assertIn("renpy 或 rpgmaker_mv", self.page.error_labels["engine"].text())
        self.assertEqual(
            {issue.field_key for issue in self.page.validate()},
            {"engine"},
        )

        engine_widget = self.page.field_widgets["engine"]
        self.assertEqual(engine_widget.currentText(), "null")
        engine_widget.setCurrentIndex(engine_widget.findData("renpy"))
        self.assertEqual(self.page.collect()["engine"], "renpy")
        self.assertEqual(self.page.validate(), [])

    def test_engine_sections_and_labels_follow_selected_engine(self) -> None:
        engine_changes: list[str] = []
        page = ProjectSettingsPage(on_engine_changed=engine_changes.append)
        self.addCleanup(page.widget.deleteLater)
        page.widget.show()
        self._app.processEvents()

        # Default Ren'Py shows prepare group and hides MV/SugarCube groups.
        self.assertFalse(page._renpy_prepare_group.isHidden())
        self.assertTrue(page._mv_group.isHidden())
        self.assertTrue(page._sugarcube_group.isHidden())
        self.assertFalse(page._common_row_widgets["tl_subdir"].isHidden())
        self.assertFalse(page._common_row_widgets["include_files"].isHidden())
        self.assertEqual(page._project_root_label.text(), "游戏 work 目录：")
        self.assertIn("Ren'Py", page.engine_hint_label.text())

        # Load values for hidden fields before switching engines to confirm preservation.
        page.load(
            {
                "engine": "rpgmaker_mv",
                "tl_subdir": "game/tl/custom",
                "sugarcube_source_html": "story.html",
                "mv_source_root": "C:/MV/src",
            }
        )
        self.assertEqual(engine_changes, [])
        self.assertTrue(page._renpy_prepare_group.isHidden())
        self.assertFalse(page._mv_group.isHidden())
        self.assertTrue(page._sugarcube_group.isHidden())
        self.assertTrue(page._common_row_widgets["tl_subdir"].isHidden())
        self.assertFalse(page._common_row_widgets["include_files"].isHidden())
        self.assertEqual(page._project_root_label.text(), "目标游戏内容目录：")

        engine_combo = page.field_widgets["engine"]
        engine_combo.setCurrentIndex(engine_combo.findData("sugarcube"))
        self.assertEqual(engine_changes, ["sugarcube"])
        self.assertTrue(page._renpy_prepare_group.isHidden())
        self.assertTrue(page._mv_group.isHidden())
        self.assertFalse(page._sugarcube_group.isHidden())
        self.assertTrue(page._common_row_widgets["tl_subdir"].isHidden())
        self.assertTrue(page._common_row_widgets["include_files"].isHidden())
        self.assertTrue(page._common_row_widgets["include_prefixes"].isHidden())
        self.assertEqual(page._project_root_label.text(), "项目根目录：")

        collected = page.collect()
        self.assertEqual(collected["tl_subdir"], "game/tl/custom")
        self.assertEqual(collected["mv_source_root"], "C:/MV/src")
        self.assertEqual(collected["sugarcube_source_html"], "story.html")

        # Invalid engine reveals all sections; focus_issue reveals hidden field's section.
        page.load({"engine": "godot"})
        self.assertFalse(page._renpy_prepare_group.isHidden())
        self.assertFalse(page._mv_group.isHidden())
        self.assertFalse(page._sugarcube_group.isHidden())
        self.assertIn("不受支持", page.engine_hint_label.text())

        engine_combo.setCurrentIndex(engine_combo.findData("renpy"))
        self.assertTrue(page._mv_group.isHidden())
        self.assertTrue(page.focus_issue(SettingsIssue("project", "mv_source_root", "invalid")))
        self.assertFalse(page._mv_group.isHidden())


if __name__ == "__main__":
    unittest.main()
