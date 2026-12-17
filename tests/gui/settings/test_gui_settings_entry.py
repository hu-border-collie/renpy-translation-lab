"""Behavior and window-size contracts for issue #540 phases A and B."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tests.support import gui_test_support
from providers import model_profiles_editor as editor

try:
    from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt
    from PySide6.QtGui import QAccessible
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QLabel, QPushButton, QWidget
except ImportError as exc:
    MainWindow = None
    IMPORT_ERROR = exc
else:
    from gui_qt.app import MainWindow, _SETTINGS_PAGE_SPECS
    from gui_qt.appearance.theme import apply_theme
    IMPORT_ERROR = None


def example_config() -> dict:
    """Original offline fixture: two generation profiles, no credential values."""
    section = editor.initial_section(
        provider_label="示例连接", profile_label="示例主模型", model="example-main",
    )
    section = editor.add_profile(
        section, label="示例备用模型", provider_id=editor.provider_ids(section)[0],
        model="example-alternate",
    )
    return {"model_routing": section}


@gui_test_support.skip_unless_gui(MainWindow is None, IMPORT_ERROR)
class SettingsEntryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        # processEvents() alone leaves DeferredDelete events pending when no
        # Qt exec() loop runs. Drain closed windows before a global QSS change
        # can repolish hundreds of stale trees from preceding test modules.
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        stylesheet = self.app.styleSheet()
        self.addCleanup(self.app.setStyleSheet, stylesheet)
        apply_theme(self.app, Path(__file__).parents[3] / "gui_qt/resources", "light")
        self.window = MainWindow()
        self.config = example_config()
        self.load = mock.patch.object(
            self.window.state, "load_translator_config",
            side_effect=lambda: copy.deepcopy(self.config),
        )
        self.load.start()
        self.addCleanup(self.load.stop)
        self.save = mock.patch.object(self.window.state, "save_translator_config")
        self.save_mock = self.save.start()
        self.addCleanup(self.save.stop)
        self.window.resize(960, 640)
        self.window.show()
        self.window._focus_settings_section("profiles")
        self.process()

    def tearDown(self) -> None:
        gui_test_support.close_main_window(self.window)
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.process()

    def process(self) -> None:
        for _ in range(8):
            self.app.processEvents()

    def assert_in_viewport(self, widget, viewport) -> None:
        top_left = widget.mapTo(viewport, QPoint(0, 0))
        self.assertTrue(viewport.rect().contains(top_left), widget.objectName())
        self.assertTrue(
            viewport.rect().contains(top_left + QPoint(widget.width() - 1, widget.height() - 1)),
            widget.objectName(),
        )

    def assert_category_visible(self, item) -> None:
        nav = self.window.settings_nav
        rect = nav.visualItemRect(item)
        viewport = nav.viewport().rect()
        self.assertTrue(viewport.contains(rect.center()))
        self.assertGreaterEqual(rect.left(), viewport.left())
        self.assertLessEqual(rect.right(), viewport.right())

    def test_theme_setup_does_not_restyle_closed_pending_windows(self) -> None:
        restyled = []

        class ClosingWindow(QWidget):
            def event(self, event):
                if event.type() == QEvent.Type.StyleChange:
                    restyled.append(True)
                return super().event(event)

        previous = ClosingWindow()
        previous.close()
        previous.deleteLater()
        other = SettingsEntryTests("test_defaults_are_editable_at_top_before_provider_details")
        try:
            other.setUp()
            self.assertEqual(restyled, [])
        finally:
            other.tearDown()
            other.doCleanups()

    def test_defaults_are_editable_at_top_before_provider_details(self) -> None:
        page = self.window._profiles_page()
        self.assertEqual(page.widget.verticalScrollBar().value(), 0)
        for control in (page.default_profile_combo, page.default_strategy_combo):
            self.assert_in_viewport(control, page.widget.viewport())
        self.assertEqual(page.section_tabs.currentIndex(), 0)
        self.assertFalse(page.profiles_group.isVisible())
        self.assertFalse(page.providers_group.isVisible())
        self.assertFalse(page.notice_group.isVisible())
        self.assert_in_viewport(page.readiness_label, page.widget.viewport())
        self.assertIn("未验证", page.readiness_label.text())
        alternate = editor.profile_ids(self.config["model_routing"])[1]
        page.default_profile_combo.setCurrentIndex(page.default_profile_combo.findData(alternate))
        page.default_strategy_combo.setCurrentIndex(page.default_strategy_combo.findData("sync"))
        self.assertEqual(page.collect()["model_routing"]["defaults"], {
            "primary_profile_id": alternate, "execution_strategy": "sync",
        })
        self.save_mock.assert_not_called()

    def test_direct_model_entry_reveals_defaults_in_active_narrow_window(self) -> None:
        self.window._focus_settings_section("models")
        self.window.activateWindow()
        self.window.setFocus()
        self.process()
        button = next(
            button for button in self.window.findChildren(QPushButton)
            if button.text() == "打开统一模型编辑器"
        )
        button.setFocus()
        button.click()
        self.process()
        page = self.window._profiles_page()
        self.assert_in_viewport(page.default_profile_combo, page.widget.viewport())
        self.assert_in_viewport(page.default_strategy_combo, page.widget.viewport())
        self.assertIsNot(self.app.focusWidget(), page.remove_btn)
        self.save_mock.assert_not_called()

    def test_all_categories_select_real_pages_and_sync_with_direct_navigation(self) -> None:
        nav = self.window.settings_nav
        self.assertEqual(nav.count(), 11)
        self.assertFalse(nav.isWrapping())
        # Force overflow with room for each label, independent of platform fonts.
        widest = max(
            nav.visualItemRect(nav.item(index)).width()
            for index in range(nav.count())
            if not nav.item(index).isHidden()
        )
        self.assertEqual(
            {key for index, (key, _label, _builder) in enumerate(_SETTINGS_PAGE_SPECS) if nav.item(index).isHidden()},
            {"models", "litellm"},
        )
        margins = nav.contentsMargins()
        nav.setFixedWidth(2 * widest + margins.left() + margins.right())
        self.process()
        self.assert_in_viewport(nav, self.window._config_tab)
        self.assertTrue(nav.horizontalScrollBar().isVisible())
        self.assertGreater(nav.horizontalScrollBar().maximum(), 0)
        nav.setFocus()
        QTest.keyClick(nav, Qt.Key.Key_End)
        self.process()
        self.assertEqual(nav.currentRow(), self.window._settings_nav_rows["advanced"])
        self.assertEqual(self.window._settings_coordinator.active_key, "advanced")
        self.assert_category_visible(nav.currentItem())
        QTest.keyClick(nav, Qt.Key.Key_Left)
        self.assertEqual(nav.currentRow(), self.window._settings_nav_rows["shortcuts"])
        QTest.keyClick(nav, Qt.Key.Key_Right)
        self.assertEqual(nav.currentRow(), self.window._settings_nav_rows["advanced"])
        QTest.keyClick(nav, Qt.Key.Key_Home)
        self.process()
        self.assertEqual(nav.currentRow(), 0)
        self.assert_category_visible(nav.currentItem())
        nav.horizontalScrollBar().setValue(nav.horizontalScrollBar().maximum())
        self.process()
        QTest.mouseClick(
            nav.viewport(), Qt.MouseButton.LeftButton,
            pos=nav.visualItemRect(nav.item(nav.count() - 1)).center(),
        )
        self.assertEqual(self.window._settings_coordinator.active_key, "advanced")
        for index, (key, label, _builder) in enumerate(_SETTINGS_PAGE_SPECS):
            item = nav.item(index)
            if item.isHidden():
                self.window._focus_settings_section(key)
                self.process()
                self.assertEqual(nav.currentRow(), index)
                self.assertEqual(self.window._settings_coordinator.active_key, key)
                continue
            nav.scrollToItem(item)
            self.process()
            rect = nav.visualItemRect(item)
            self.assert_category_visible(item)
            QTest.mouseClick(nav.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
            self.process()
            self.assertEqual(item.text(), label)
            self.assertEqual(nav.currentRow(), index)
            self.assertEqual(self.window._settings_coordinator.active_key, key)
            self.assertIs(
                self.window.settings_stack.currentWidget(),
                self.window._settings_coordinator.page(key).widget,
            )
        self.window._focus_settings_section("profiles")
        self.assertEqual(nav.currentRow(), self.window._settings_nav_rows["profiles"])
        nav.setCurrentRow(self.window._settings_nav_rows["models"])
        self.assertEqual(self.window._settings_coordinator.active_key, "models")
        self.save_mock.assert_not_called()

    def test_category_scroll_navigation_preserves_page_and_edits_after_resize_and_theme_changes(self) -> None:
        nav = self.window.settings_nav
        page = self.window._profiles_page()
        page.profile_label_edit.setText("分类切换前未保存")
        page.profile_label_edit.editingFinished.emit()
        edited = page.collect()
        for theme in ("dark", "light"):
            apply_theme(self.app, Path(__file__).parents[3] / "gui_qt/resources", theme)
            for size in ((960, 640), (1280, 800), (1920, 1080), (960, 640)):
                self.window.resize(*size)
                self.process()
                self.assert_in_viewport(nav, self.window._config_tab)
                self.assertEqual(nav.width(), self.window.settings_stack.width())
                self.assertEqual(len({
                    nav.visualItemRect(nav.item(index)).top()
                    for index in range(nav.count())
                    if not nav.item(index).isHidden()
                }), 1)
                nav.setFocus()
                QTest.keyClick(nav, Qt.Key.Key_End)
                self.process()
                self.assertEqual(self.window._settings_coordinator.active_key, "advanced")
                self.assert_category_visible(nav.currentItem())
                self.window._focus_settings_section("profiles")
                self.process()
                self.assertEqual(nav.currentRow(), self.window._settings_nav_rows["profiles"])
                self.assertIs(self.window._profiles_page(), page)
                self.assertEqual(page.collect(), edited)
        self.save_mock.assert_not_called()

    def test_model_links_resize_and_refresh_preserve_unsaved_edits_and_selection(self) -> None:
        page = self.window._profiles_page()
        alternate = editor.profile_ids(self.config["model_routing"])[1]
        page.profiles_list.setCurrentRow(1)
        page.profile_label_edit.setText("未保存的示例名称")
        page.profile_label_edit.editingFinished.emit()
        edited = page.collect()
        for size in ((1280, 800), (1920, 1080), (960, 640)):
            self.window.resize(*size)
            self.window._focus_settings_section("models")
            self.window._models_page().model_navigation_buttons["litellm"].click()
            self.assertEqual(self.window.settings_nav.currentRow(), self.window._settings_nav_rows["litellm"])
            self.window._litellm_page().model_navigation_buttons["profiles"].click()
            self.assertIs(self.window._profiles_page(), page)
            page._refresh_all()
            self.process()
            self.assertEqual(page._selected_profile_id, alternate)
            self.assertEqual(page.collect(), edited)
            self.assertEqual(self.window.settings_nav.currentRow(), self.window._settings_nav_rows["profiles"])
        self.save_mock.assert_not_called()

    def test_first_profile_edit_stays_dirty_when_other_settings_pages_load(self) -> None:
        page = self.window._profiles_page()
        self.assertFalse(self.window._config_tab_has_unsaved_changes())
        page.profile_label_edit.setText("原创未保存名称")
        page.profile_label_edit.editingFinished.emit()
        edited = page.collect()
        self.assertTrue(self.window._config_tab_has_unsaved_changes())
        self.assertIsNotNone(self.window._settings_coordinator.leave_guard_prompt(
            "close", current=self.window._current_config_ui_snapshot(),
        ))
        for key in ("models", "litellm", "context", "advanced", "profiles"):
            self.window._focus_settings_section(key)
            self.process()
            self.assertTrue(self.window._config_tab_has_unsaved_changes(), key)
            self.assertEqual(page.collect(), edited)
        self.save_mock.assert_not_called()

    def test_model_list_detail_reflow_keeps_selection_and_unfinished_text(self) -> None:
        page = self.window._profiles_page()
        page.section_tabs.setCurrentIndex(1)
        self.process()
        page.profiles_list.setCurrentRow(1)
        selected = page.profiles_list.currentItem().data(Qt.ItemDataRole.UserRole)
        page.profile_model_edit.setText("original-long-model-id/" * 12)
        page.provider_base_url_edit.setText("https://offline.example/" + "long-path/" * 12)
        page.capabilities_toggle.click()
        for size in ((1920, 1080), (960, 640), (1280, 800), (1920, 1080)):
            self.window.resize(*size)
            self.process()
            list_pos = page.profiles_group.mapTo(page.body, QPoint(0, 0))
            detail_pos = page.profile_editor_group.mapTo(page.body, QPoint(0, 0))
            if size[0] in (1280, 1920):
                self.assertEqual(self.window.app_sidebar.width(), 224)
                self.assertGreater(detail_pos.x(), list_pos.x() + page.profiles_group.width())
                self.assertEqual(detail_pos.y(), list_pos.y())
                self.assertGreater(page.profile_model_combo.width(), 200)
            elif size[0] == 960:
                # Auto-compact (< 1008px) frees 168px so master/detail stay side-by-side.
                self.assertEqual(self.window.app_sidebar.width(), 56)
                # Expanding the sidebar at 960px drops below SettingsMasterDetail's threshold
                # and verifies vertical stacked reflow still preserves edits and selection.
                self.window.sidebar_collapse_btn.click()
                self.window._finish_sidebar_animation()
                self.process()
                self.assertEqual(self.window.app_sidebar.width(), 224)
                list_pos = page.profiles_group.mapTo(page.body, QPoint(0, 0))
                detail_pos = page.profile_editor_group.mapTo(page.body, QPoint(0, 0))
                self.assertGreater(detail_pos.y(), list_pos.y())
            self.assertEqual(page.profiles_list.currentItem().data(Qt.ItemDataRole.UserRole), selected)
            self.assertEqual(page.profile_model_edit.text(), "original-long-model-id/" * 12)
            self.assertEqual(page.provider_base_url_edit.text(), "https://offline.example/" + "long-path/" * 12)
            self.assertTrue(page.capabilities_toggle.isChecked())
            page.widget.ensureWidgetVisible(page.profile_model_edit)
            self.process()
            self.assert_in_viewport(page.profile_model_edit, page.widget.viewport())
            page.section_tabs.setCurrentIndex(2)
            self.process()
            page.widget.ensureWidgetVisible(page.provider_base_url_edit)
            self.process()
            self.assert_in_viewport(page.provider_base_url_edit, page.widget.viewport())
            page.section_tabs.setCurrentIndex(1)
            self.process()
        self.save_mock.assert_not_called()

    def test_model_editor_sections_are_keyboard_reachable_without_saving(self) -> None:
        page = self.window._profiles_page()
        original = page.collect()
        page.section_tabs.setFocus()
        for index, control in ((1, page.profile_model_edit), (2, page.provider_base_url_edit)):
            QTest.keyClick(page.section_tabs, Qt.Key.Key_Right)
            self.process()
            self.assertEqual(page.section_tabs.currentIndex(), index)
            self.assertTrue(control.isVisible())
            page.widget.ensureWidgetVisible(control)
            self.process()
            self.assert_in_viewport(control, page.widget.viewport())
        self.assertEqual(page.collect(), original)
        self.save_mock.assert_not_called()

    def test_direct_entry_returns_from_connection_editor_to_defaults(self) -> None:
        page = self.window._profiles_page()
        page.section_tabs.setCurrentIndex(2)
        self.process()
        page.widget.verticalScrollBar().setValue(page.widget.verticalScrollBar().maximum())
        self.window._focus_settings_section("profiles")
        self.process()
        self.assertEqual(page.section_tabs.currentIndex(), 0)
        self.assertEqual(page.widget.verticalScrollBar().value(), 0)
        self.assert_in_viewport(page.default_profile_combo, page.widget.viewport())
        self.save_mock.assert_not_called()

    def test_catalog_refresh_requires_saved_connection_but_allows_model_edits(self) -> None:
        page = self.window._profiles_page()
        profile_id = page._selected_profile_id
        provider_id = page._selected_provider_id
        page._section = editor.update_provider(
            page._section, provider_id, base_url="https://new.example/v1",
        )
        with mock.patch.object(self.window, "_start_cli_command") as start, mock.patch(
            "gui_qt.app.message_box_information",
        ) as explain:
            self.window._on_profile_models({"profile_id": profile_id})
        start.assert_not_called()
        explain.assert_called_once()
        self.assertIn("保存", explain.call_args.args[1])
        page.load(self.config)
        page.profile_model_edit.setText("unlisted-new-model")
        page.profile_model_edit.editingFinished.emit()
        with mock.patch.object(self.window, "_start_cli_command", return_value=True) as start:
            self.window._on_profile_models({"profile_id": profile_id})
        start.assert_called_once()
        self.save_mock.assert_not_called()

    def test_load_states_remain_distinct_and_legacy_expansion_survives_navigation_reload(self) -> None:
        page = self.window._profiles_page()
        for config in ({}, {"model_routing": []}, {"model_routing": {}}, example_config()):
            self.config = config
            self.window._load_config_to_ui(refresh_task_gates=False, pages={"profiles"})
            expected = {"model_routing": config["model_routing"]} if "model_routing" in config else {}
            self.assertEqual(page.collect(), expected)
            if config.get("model_routing") == []:
                self.assertTrue(page.remove_btn.isVisible())
                self.assert_in_viewport(page.remove_btn, page.widget.viewport())
                page.remove_btn.click()
                self.assertEqual(page.collect(), {"model_routing": None})
                page.reset()
                self.assertEqual(page.collect(), expected)
        self.config = {"sync": {"model": "legacy-example"}, "batch": {}}
        self.window._load_config_to_ui(refresh_task_gates=False, pages={"profiles"})
        page.legacy_fields_toggle.click()
        self.window._focus_settings_section("models")
        self.window._focus_settings_section("profiles")
        self.window._load_config_to_ui(refresh_task_gates=False, pages={"profiles"})
        self.process()
        self.assertTrue(page.legacy_fields_toggle.isChecked())
        self.assertTrue(page.legacy_fields_label.isVisible())
        self.assertEqual(page.collect(), {})
        self.save_mock.assert_not_called()

    def test_save_and_reload_use_host_transaction_keep_page_and_selection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            game_root = Path(directory) / "work"
            game_root.mkdir()
            config_path = Path(directory) / "translator_config.json"
            self.config["game_root"] = str(game_root)
            config_path.write_text(json.dumps(self.config), encoding="utf-8")

            def save_config(config):
                config_path.write_text(json.dumps(config), encoding="utf-8")
                self.config = json.loads(config_path.read_text(encoding="utf-8"))

            self.save_mock.side_effect = save_config
            with (
                mock.patch.object(self.window.state, "get_game_root", return_value=game_root),
                mock.patch.object(self.window.state, "normalize_game_root", return_value=(game_root, False)),
            ):
                page = self.window._profiles_page()
                alternate = editor.profile_ids(self.config["model_routing"])[1]
                page.profiles_list.setCurrentRow(1)
                page.providers_list.setCurrentRow(0)
                provider_id = page._selected_provider_id
                page.default_profile_combo.setCurrentIndex(page.default_profile_combo.findData(alternate))
                page.default_strategy_combo.setCurrentIndex(page.default_strategy_combo.findData("sync"))
                expected = page.collect()["model_routing"]
                self.window._focus_settings_section("advanced")
                advanced = self.window._settings_coordinator.page("advanced")
                advanced.field_widgets["sync_chunk_size"].setValue(73)
                advanced.search_edit.setText("没有匹配-original-fixture")
                self.window._focus_settings_section("profiles")
                self.save_mock.assert_not_called()
                self.assertTrue(self.window._on_save_config())
                self.assertEqual(self.save_mock.call_count, 1)
                saved = json.loads(config_path.read_text(encoding="utf-8"))
                self.assertEqual(saved["model_routing"], expected)
                self.assertEqual(saved["sync"]["chunk_size"], 73)
                self.assertTrue((game_root / "project_context_settings.json").exists())
                self.assertEqual(self.window.settings_nav.currentRow(), self.window._settings_nav_rows["profiles"])
                self.assertEqual(page._selected_profile_id, alternate)
                self.assertEqual(page._selected_provider_id, provider_id)
                self.assertFalse(self.window._config_tab_has_unsaved_changes())
                page.default_strategy_combo.setCurrentIndex(page.default_strategy_combo.findData("gemini_batch"))
                advanced.field_widgets["sync_chunk_size"].setValue(19)
                self.assertTrue(self.window._config_tab_has_unsaved_changes())
                self.window._on_reload_config()
                self.assertIs(self.window._profiles_page(), page)
                self.assertEqual(page.collect()["model_routing"], expected)
                self.assertEqual(advanced.collect()["sync_chunk_size"], 73)
                self.assertEqual(page.default_strategy_combo.currentData(), "sync")
                self.assertEqual(page._selected_profile_id, alternate)
                self.assertEqual(page._selected_provider_id, provider_id)
                self.assertEqual(self.window.settings_nav.currentRow(), self.window._settings_nav_rows["profiles"])
                self.assertFalse(self.window._config_tab_has_unsaved_changes())
                self.assertEqual(self.save_mock.call_count, 1)

    def test_first_save_materialization_preserves_explicit_invalid_raw_removal(self) -> None:
        self.config = {"model_routing": ["invalid-example"]}
        self.window._load_config_to_ui(refresh_task_gates=False, pages={"profiles"})
        page = self.window._profiles_page()
        page.remove_btn.click()
        self.window._ensure_settings_pages_for_config()
        self.assertEqual(page.collect(), {"model_routing": None})
        self.assertEqual(page.validate(), [])
        self.assertEqual(page.notice_group.title(), "等待保存移除操作")
        page.reset()
        self.assertEqual(page.collect(), {"model_routing": ["invalid-example"]})
        self.assertEqual(len(page.validate()), 1)
        self.save_mock.assert_not_called()

    def test_invalid_mapping_readiness_updates_after_explicit_default_repair(self) -> None:
        page = self.window._profiles_page()
        section = copy.deepcopy(self.config["model_routing"])
        section["defaults"]["primary_profile_id"] = ""
        page.load({"model_routing": section})
        self.assertEqual(page.collect()["model_routing"], section)
        self.assertIn("保存会被阻止", page.readiness_label.text())
        self.assertEqual(page.default_profile_combo.currentData(), "")
        primary = editor.profile_ids(section)[0]
        page.default_profile_combo.setCurrentIndex(page.default_profile_combo.findData(primary))
        self.assertEqual(page.validate(), [])
        self.assertIn("校验通过", page.readiness_label.text())
        self.save_mock.assert_not_called()

    def test_dynamic_field_names_and_label_targets(self) -> None:
        from gui_qt.settings.settings_schema import ADVANCED_SETTING_FIELD_BY_KEY

        for section in ("project", "context", "advanced"):
            self.window._focus_settings_section(section)
            self.process()
            page = getattr(self.window, f"_{section}_page")()
            labels = page.widget.findChildren(QLabel)
            self.assertTrue(page.field_widgets)
            for key, control in page.field_widgets.items():
                field = ADVANCED_SETTING_FIELD_BY_KEY[key]
                self.assertEqual(control.accessibleName(), field.label, key)
                interface = QAccessible.queryAccessibleInterface(control)
                name = interface.text(QAccessible.Text.Name)
                if isinstance(control, QComboBox) and name != field.label:
                    # Qt on Linux exposes the current option as Name and the field via Label.
                    self.assertEqual(name, control.currentText(), key)
                    self.assertIn(field.label, [
                        label.text(QAccessible.Text.Name).rstrip("：")
                        for label, relation in interface.relations()
                        if relation & QAccessible.RelationFlag.Label
                    ], key)
                else:
                    self.assertEqual(name, field.label, key)
                if section == "context" and isinstance(control, QCheckBox):
                    self.assertEqual(control.text(), field.label)
                    continue
                target = control
                if field.kind == "gemini_catalog_list":
                    target = control._catalog_list
                    self.assertEqual(control.focusProxy(), target)
                    self.assertEqual(target.accessibleName(), field.label)
                    self.assertIn(field.label, control._catalog_entry.accessibleName())
                buddies = [label for label in labels if label.buddy() is target]
                self.assertEqual(len(buddies), 1, key)
                self.assertEqual(buddies[0].text().rstrip("："), field.label)

    def test_dynamic_catalog_search_focuses_named_list_then_entry(self) -> None:
        self.window._focus_settings_section("advanced")
        self.process()
        page = self.window._advanced_page()
        for key in ("catalog_gemini_models", "catalog_gemini_embedding_models"):
            page.search_edit.setText(key)
            page.search_edit.setFocus()
            QTest.keyClick(page.search_edit, Qt.Key.Key_Return)
            self.process()
            catalog = page.field_widgets[key]
            self.assertIs(self.app.focusWidget(), catalog._catalog_list)
            QTest.keyClick(catalog._catalog_list, Qt.Key.Key_Tab)
            self.process()
            self.assertIs(self.app.focusWidget(), catalog._catalog_entry)

    def test_dynamic_context_checkbox_text_and_space_toggle_once(self) -> None:
        self.window._focus_settings_section("context")
        self.process()
        box = self.window._context_page().field_widgets["sync_rag_enabled"]
        before = box.isChecked()
        QTest.mouseClick(box, Qt.MouseButton.LeftButton, pos=QPoint(32, box.height() // 2))
        self.assertEqual(box.isChecked(), not before)
        self.assertIs(self.app.focusWidget(), box)
        QTest.keyClick(box, Qt.Key.Key_Space)
        self.assertEqual(box.isChecked(), before)

    def test_dynamic_project_label_targets_sdk_editor_and_respects_disabled_checkbox(self) -> None:
        self.window._focus_settings_section("project")
        self.process()
        page = self.window._project_page()
        for key in ("prepare_renpy_sdk_dir", "prepare_enabled"):
            editor = page.field_widgets[key]
            labels = [item for item in page.widget.findChildren(QLabel) if item.buddy() is editor]
            self.assertEqual(len(labels), 1, key)
            label = labels[0]
            page.widget.ensureWidgetVisible(label)
            self.process()
            if isinstance(editor, QCheckBox):
                before = editor.isChecked()
                QTest.mouseClick(label, Qt.MouseButton.LeftButton)
                self.assertEqual(editor.isChecked(), not before)
                editor.setEnabled(False)
                QTest.mouseClick(label, Qt.MouseButton.LeftButton)
                self.assertEqual(editor.isChecked(), not before)
            else:
                QTest.mouseClick(label, Qt.MouseButton.LeftButton)
                self.assertIs(self.app.focusWidget(), editor)

    def assert_cursor_visible(self, editor, page) -> None:
        cursor = editor.cursorRect()
        self.assertTrue(editor.viewport().rect().contains(cursor))
        cursor.moveTopLeft(editor.viewport().mapTo(page.viewport(), cursor.topLeft()))
        self.assertTrue(page.viewport().rect().contains(cursor), cursor)

    def test_multiline_focus_and_typing_stay_above_settings_footer(self) -> None:
        self.window._focus_settings_section("advanced")
        self.process()
        fields = self.window._advanced_setting_widgets
        page = self.window.settings_stack.currentWidget()
        editor = fields["batch_safety_settings"]
        previous = fields["batch_retry_max_source_chars"]
        previous.setFocus()
        QTest.keyClick(previous, Qt.Key.Key_Tab)
        self.process()
        self.assertIs(self.app.focusWidget(), editor)
        self.assert_in_viewport(editor, page.viewport())

        # Manual page scrolling stays possible until the next edit or cursor move.
        page.verticalScrollBar().setValue(0)
        self.process()
        self.assertEqual(page.verticalScrollBar().value(), 0)
        QTest.keyClick(editor, Qt.Key.Key_End)
        for _ in range(6):
            QTest.keyClick(editor, Qt.Key.Key_Return)
        QTest.keyClicks(editor, "EXAMPLE")
        self.process()
        self.assertTrue(editor.toPlainText().endswith("\n" * 6 + "EXAMPLE"))
        self.assert_cursor_visible(editor, page)

    def test_focused_multiline_field_stays_visible_when_page_shrinks(self) -> None:
        self.window.resize(960, 960)
        self.window._focus_settings_section("advanced")
        self.process()
        editor = self.window._advanced_setting_widgets["batch_safety_settings"]
        page = self.window.settings_stack.currentWidget()
        editor.setFocus()
        self.process()
        self.assert_in_viewport(editor, page.viewport())
        self.window.resize(960, 640)
        self.process()
        self.assertIs(self.app.focusWidget(), editor)
        self.assert_in_viewport(editor, page.viewport())

    def test_multiline_tab_navigation_preserves_project_and_advanced_values(self) -> None:
        for section, first, second in (
            ("project", "include_files", "include_prefixes"),
            ("advanced", "batch_safety_settings", "sync_chunk_size"),
        ):
            with self.subTest(section=section):
                self.window._focus_settings_section(section)
                self.process()
                fields = self.window._advanced_setting_widgets
                editor, following = fields[first], fields[second]
                original = editor.toPlainText()
                editor.setFocus()
                QTest.keyClick(editor, Qt.Key.Key_Tab)
                self.process()
                self.assertEqual(editor.toPlainText(), original)
                self.assertIs(self.app.focusWidget(), following)
                viewport = self.window.settings_stack.currentWidget().viewport()
                self.assert_in_viewport(following, viewport)
                QTest.keyClick(following, Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
                self.process()
                self.assertIs(self.app.focusWidget(), editor)
                self.assert_in_viewport(editor, viewport)

    def test_tall_multiline_field_tracks_only_the_active_cursor(self) -> None:
        self.window._focus_settings_section("project")
        self.process()
        fields = self.window._advanced_setting_widgets
        page = self.window.settings_stack.currentWidget()
        editor = fields["include_files"]
        editor.setMinimumHeight(page.viewport().height() + 100)
        editor.setPlainText("\n".join(f"part{i}.rpy" for i in range(100)))
        editor.setFocus()
        self.process()
        for key in (Qt.Key.Key_End, Qt.Key.Key_Home):
            QTest.keyClick(editor, key, Qt.KeyboardModifier.ControlModifier)
            self.process()
            self.assert_cursor_visible(editor, page)

        QTest.keyClick(editor, Qt.Key.Key_End, Qt.KeyboardModifier.ControlModifier)
        fields["tl_subdir"].setFocus()
        self.process()
        self.assert_in_viewport(fields["tl_subdir"], page.viewport())

    def test_advanced_save_preserves_inherited_settings_and_writes_explicit_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            game_root = Path(directory) / "work"
            game_root.mkdir()
            api_keys_path = Path(directory) / "api_keys.json"
            legacy = {
                "api_keys": ["replace-me"],
                "batch_target_chars": "9000",
                "batch_max_source_chars": 8000,
                "sync_max_source_chars": None,
                "max_chars": 13000,
                "batch_safety_settings": {"category": "harassment", "threshold": "BLOCK_LOW_AND_ABOVE"},
                "batch_display_name_prefix": " old-prefix ",
                "include_files": "./story\\part,1.rpy",
                "include_prefixes": ["./story/"],
            }
            api_keys_path.write_text(json.dumps(legacy), encoding="utf-8")
            self.config = {
                "game_root": str(game_root),
                "sync": {"max_source_chars": None, "target_chars": 7000},
            }

            def save_config(config):
                self.config = copy.deepcopy(config)

            self.save_mock.side_effect = save_config
            with (
                mock.patch.object(self.window.state, "api_keys_path", api_keys_path),
                mock.patch.object(self.window.state, "get_game_root", return_value=game_root),
                mock.patch.object(self.window.state, "normalize_game_root", return_value=(game_root, False)),
            ):
                self.window._focus_settings_section("advanced")
                page = self.window._settings_coordinator.page("advanced")
                self.window._focus_settings_section("project")
                project = self.window._settings_coordinator.page("project")
                self.assertEqual(json.loads(project.collect()["include_files"]), ["story/part,1.rpy"])
                self.assertEqual(project.collect()["include_prefixes"], "story/")
                self.assertEqual(page.collect()["batch_max_source_chars"], 9000)
                self.assertEqual(page.collect()["sync_max_source_chars"], 13000)
                self.assertEqual(page.collect()["batch_display_name_prefix"], "old-prefix")
                inherited_safety = [{
                    "category": "HARM_CATEGORY_HARASSMENT",
                    "threshold": "BLOCK_LOW_AND_ABOVE",
                }]
                self.assertEqual(json.loads(page.collect()["batch_safety_settings"]), inherited_safety)

                page.field_widgets["batch_chunk_size"].setValue(24)
                self.assertTrue(self.window._on_save_config())
                self.assertEqual(self.config["batch"]["chunk_size"], 24)
                self.assertNotIn("max_source_chars", self.config["batch"])
                self.assertNotIn("safety_settings", self.config["batch"])
                self.assertNotIn("display_name_prefix", self.config["batch"])
                self.assertNotIn("include_files", self.config)
                self.assertNotIn("include_prefixes", self.config)
                self.assertIsNone(self.config["sync"]["max_source_chars"])

                page.field_widgets["batch_max_source_chars"].setValue(18000)
                page.field_widgets["batch_safety_settings"].clear()
                page.field_widgets["batch_display_name_prefix"].setText("renpy-translate")
                project.field_widgets["include_files"].clear()
                project.field_widgets["include_prefixes"].clear()
                self.assertTrue(self.window._on_save_config())
                self.assertEqual(self.config["batch"]["max_source_chars"], 18000)
                self.assertEqual(self.config["batch"]["safety_settings"], [])
                self.assertEqual(self.config["batch"]["display_name_prefix"], "renpy-translate")
                self.assertEqual(self.config["include_files"], [])
                self.assertEqual(self.config["include_prefixes"], [])
                self.assertEqual(page.collect()["batch_max_source_chars"], 18000)
                self.assertEqual(json.loads(page.collect()["batch_safety_settings"]), [])
                self.assertNotIn("api_keys", self.config)
                self.assertEqual(json.loads(api_keys_path.read_text(encoding="utf-8")), legacy)

    def test_batch_macro_suggestion_persists_and_respects_an_explicit_clear(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            game_root = Path(directory) / "work"
            game_root.mkdir()
            macro_file = game_root / "macro_setting.md"
            macro_file.write_text("Use a calm tone.", encoding="utf-8")
            config_path = Path(directory) / "translator_config.json"
            self.config = {"game_root": str(game_root)}

            def save_config(config):
                state = self.window.state
                type(state).save_translator_config(state, config)
                self.config = json.loads(config_path.read_text(encoding="utf-8"))

            self.save_mock.side_effect = save_config
            with (
                mock.patch.object(self.window.state, "config_path", config_path),
                mock.patch.object(self.window.state, "get_game_root", return_value=game_root),
                mock.patch.object(self.window.state, "normalize_game_root", return_value=(game_root, False)),
            ):
                self.window._focus_settings_section("advanced")
                page = self.window._settings_coordinator.page("advanced")
                field = page.field_widgets["batch_macro_setting_file"]
                self.assertEqual(field.text(), "macro_setting.md")
                self.assertTrue(self.window._on_save_config())
                self.assertEqual(Path(self.config["batch"]["macro_setting_file"]), macro_file.resolve())

                del self.config["batch"]["macro_setting_file"]
                self.window._load_config_to_ui(refresh_task_gates=False, pages={"advanced"})
                self.assertEqual(field.text(), "macro_setting.md")
                field.clear()
                self.assertTrue(self.window._on_save_config())
                self.assertEqual(self.config["batch"]["macro_setting_file"], "")
                self.assertEqual(field.text(), "")

                macro_file.unlink()
                del self.config["batch"]["macro_setting_file"]
                self.window._load_config_to_ui(refresh_task_gates=False, pages={"advanced"})
                self.assertEqual(field.text(), "")
                self.assertTrue(self.window._on_save_config())
                self.assertNotIn("macro_setting_file", self.config.get("batch", {}))

    def test_invalid_disk_settings_show_errors_and_block_save_without_overwriting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            game_root = Path(directory) / "work"
            game_root.mkdir()
            config_path = Path(directory) / "translator_config.json"
            original = {
                "game_root": str(game_root),
                "sync": {"chunk_size": "bad", "rag": {"embedding_backend": "vertex"}},
            }
            config_path.write_text(json.dumps(original), encoding="utf-8")
            self.config = json.loads(config_path.read_text(encoding="utf-8"))

            def save_config(config):
                config_path.write_text(json.dumps(config), encoding="utf-8")
                self.config = json.loads(config_path.read_text(encoding="utf-8"))

            self.save_mock.side_effect = save_config
            with (
                mock.patch.object(self.window.state, "get_game_root", return_value=game_root),
                mock.patch.object(self.window.state, "normalize_game_root", return_value=(game_root, False)),
                mock.patch("gui_qt.app.message_box_warning"),
            ):
                self.window._focus_settings_section("advanced")
                advanced = self.window._settings_coordinator.page("advanced")
                self.assertIn("整数", advanced.error_labels["sync_chunk_size"].text())
                self.assertIn("openai_compatible", advanced.error_labels["sync_rag_embedding_backend"].text())
                self.assertFalse(self.window._config_tab_has_unsaved_changes())
                self.assertFalse(self.window._on_save_config())
                self.save_mock.assert_not_called()
                self.assertEqual(json.loads(config_path.read_text(encoding="utf-8")), original)
