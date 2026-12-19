"""Chinese button labels for shared message-box helpers."""
from __future__ import annotations

import unittest
from unittest import mock

import tests.support.gui_test_support as gui_test_support

try:
    from PySide6.QtWidgets import QApplication, QDialogButtonBox, QInputDialog, QMessageBox

    from gui_qt.widgets.widget_helpers import (
        build_information_box,
        build_question_box,
        build_warning_box,
        input_dialog_int,
        input_dialog_item,
        input_dialog_text,
        message_box_information,
        message_box_question,
        message_box_warning,
    )
    from gui_qt.app import MainWindow
except ImportError as exc:
    message_box_question = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@gui_test_support.skip_unless_gui(message_box_question is None, IMPORT_ERROR)
class GuiMessageBoxZhTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_build_question_buttons_use_chinese_labels_and_roles(self) -> None:
        box = build_question_box(
            None,
            "测试",
            "内容",
            yes_text="是",
            no_text="否",
            cancel_text="取消",
        )
        labels = {btn.text() for btn in box.buttons()}
        self.assertEqual(labels, {"是", "否", "取消"})
        roles = {box.buttonRole(btn) for btn in box.buttons()}
        self.assertEqual(
            roles,
            {
                QMessageBox.ButtonRole.YesRole,
                QMessageBox.ButtonRole.NoRole,
                QMessageBox.ButtonRole.RejectRole,
            },
        )
        self.assertEqual(box.defaultButton().text(), "是")

    def test_build_question_default_button_follows_default_argument(self) -> None:
        box = build_question_box(
            None,
            "测试",
            "内容",
            yes_text="继续",
            no_text="取消",
            default="no",
        )
        self.assertEqual(box.defaultButton().text(), "取消")

    def test_information_and_warning_builders_use_chinese_ok(self) -> None:
        for builder in (build_information_box, build_warning_box):
            with self.subTest(builder=builder.__name__):
                box = builder(None, "测试", "内容")
                self.assertEqual([btn.text() for btn in box.buttons()], ["确定"])
                self.assertEqual(
                    box.buttonRole(box.buttons()[0]),
                    QMessageBox.ButtonRole.AcceptRole,
                )
                self.assertEqual(box.defaultButton().text(), "确定")

    def test_main_window_font_download_confirm_uses_chinese_buttons(self) -> None:
        window = MainWindow()
        try:
            captured: list[QMessageBox] = []

            def fake_exec(box: QMessageBox) -> int:
                captured.append(box)
                return 0

            with mock.patch.object(QMessageBox, "exec", fake_exec):
                window._on_download_recommended_fonts()
            self.assertEqual(len(captured), 1)
            box = captured[0]
            labels = {btn.text() for btn in box.buttons()}
            self.assertEqual(labels, {"下载", "取消"})
            self.assertIn(
                QMessageBox.ButtonRole.YesRole,
                {box.buttonRole(btn) for btn in box.buttons()},
            )
            self.assertEqual(box.defaultButton().text(), "下载")
        finally:
            gui_test_support.close_main_window(window)
            window.deleteLater()

    def test_helpers_are_callable(self) -> None:
        self.assertTrue(callable(message_box_information))
        self.assertTrue(callable(message_box_warning))
        self.assertTrue(callable(message_box_question))

    def test_primary_property_set_on_default_message_box_buttons(self) -> None:
        for builder in (build_information_box, build_warning_box):
            with self.subTest(builder=builder.__name__):
                box = builder(None, "测试", "内容")
                self.assertTrue(box.defaultButton().property("primary"))

        question = build_question_box(None, "测试", "内容", default="yes")
        self.assertTrue(question.defaultButton().property("primary"))
        self.assertIsNotNone(question.escapeButton())

    def test_input_dialog_helpers_use_chinese_buttons(self) -> None:
        captured: list[QInputDialog] = []

        def fake_exec(dialog: QInputDialog) -> int:
            captured.append(dialog)
            return int(QInputDialog.DialogCode.Rejected)

        with mock.patch.object(QInputDialog, "exec", fake_exec):
            self.assertEqual(input_dialog_item(None, "选择", "项：", ["A", "B"]), ("A", False))
            self.assertEqual(input_dialog_text(None, "输入", "文本：", "abc"), ("abc", False))
            self.assertEqual(input_dialog_int(None, "数字", "值：", 2, 1, 10), (2, False))

        self.assertEqual(len(captured), 3)
        for dialog in captured:
            self.assertEqual(dialog.okButtonText(), "确定")
            self.assertEqual(dialog.cancelButtonText(), "取消")
            button_box = dialog.findChild(QDialogButtonBox)
            self.assertIsNotNone(button_box)
            self.assertTrue(
                button_box.button(QDialogButtonBox.StandardButton.Ok).property("primary")
            )

    def test_commit_dialogs_use_chinese_buttons_and_primary_emphasis(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from gui_qt.dialogs.custom_provider_dialog import CustomLiteLLMProviderDialog
        from gui_qt.dialogs.export_writeback_dialog import (
            ExportPreviewFacts,
            ExportWritebackDialog,
        )
        from gui_qt.dialogs.final_review_dialog import FinalReviewFindingsDialog
        from gui_qt.dialogs.revision_selection_dialog import RevisionProposalSelectionDialog
        from quality_review import revision_corpus, revision_selection

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            game_root = root / "project"
            package_dir = root / "package"
            game_root.mkdir()
            package_dir.mkdir()
            facts = ExportPreviewFacts(
                game_root=str(game_root),
                tl_dir=str(game_root / "game" / "tl" / "schinese"),
                package_dir=str(package_dir),
                pending_files=1,
                pending_lines=2,
                gate_label="可以写回翻译",
                files=(("script.rpy", 2),),
            )
            item = {
                "id": "line-1",
                "file_rel_path": "script.rpy",
                "source": "Hello",
                "current_translation": "你好",
            }
            row = {
                **item,
                "schema_version": 1,
                "occurrence_id": "line-1",
                "identity_v2": "line-1",
                "proposed_translation": "您好",
                "reason": "礼貌用语",
                "selected": False,
                "disposition": "accepted",
                "producer": {"type": "agent", "tool": "test"},
                "project_identity": {"tl_dir": "C:/tl"},
                "snapshot_digest": revision_corpus.item_snapshot_digest(
                    item["source"], item["current_translation"]
                ),
                "corpus_snapshot_digest": "a" * 64,
            }
            stage = revision_selection.build_staged_selection(
                rows=[row],
                live_items={item["id"]: item},
                live_snapshot_digest="a" * 64,
                project_identity={"game_root": "C:/game", "tl_dir": "C:/tl"},
                proposal_path="C:/proposals.jsonl",
                proposal_sha256="b" * 64,
                operation_id="op-1",
            )
            dialogs = [
                CustomLiteLLMProviderDialog(None),
                ExportWritebackDialog(None, facts=facts, start_dir=root),
                FinalReviewFindingsDialog([]),
                RevisionProposalSelectionDialog(stage),
            ]
            for dialog in dialogs:
                try:
                    button_box = dialog.findChild(QDialogButtonBox)
                    self.assertIsNotNone(button_box, dialog.__class__.__name__)
                    ok_btn = button_box.button(QDialogButtonBox.StandardButton.Ok)
                    cancel_btn = button_box.button(QDialogButtonBox.StandardButton.Cancel)
                    self.assertIsNotNone(ok_btn, dialog.__class__.__name__)
                    self.assertIsNotNone(cancel_btn, dialog.__class__.__name__)
                    self.assertTrue(ok_btn.property("primary"), dialog.__class__.__name__)
                    self.assertEqual(cancel_btn.text(), "取消", dialog.__class__.__name__)
                    self.assertNotEqual(ok_btn.text(), "OK", dialog.__class__.__name__)
                finally:
                    dialog.close()
                    dialog.deleteLater()

    def test_message_box_question_maps_clicked_button_to_reply(self) -> None:
        box = build_question_box(
            None,
            "测试",
            "内容",
            yes_text="是",
            no_text="否",
            cancel_text="取消",
        )
        roles = {
            box.buttonRole(btn): btn
            for btn in box.buttons()
        }
        yes_btn = roles[QMessageBox.ButtonRole.YesRole]
        no_btn = roles[QMessageBox.ButtonRole.NoRole]
        cancel_btn = roles[QMessageBox.ButtonRole.RejectRole]

        with mock.patch(
            "gui_qt.widgets.widget_helpers.build_question_box",
            return_value=box,
        ):
            with mock.patch.object(QMessageBox, "exec", lambda self: None):
                for btn, expected in (
                    (yes_btn, "yes"),
                    (no_btn, "no"),
                    (cancel_btn, "cancel"),
                ):
                    with self.subTest(button=btn.text()):
                        with mock.patch.object(
                            QMessageBox,
                            "clickedButton",
                            lambda self, target=btn: target,
                        ):
                            self.assertEqual(
                                message_box_question(
                                    None,
                                    "测试",
                                    "内容",
                                    cancel_text="取消",
                                ),
                                expected,
                            )


if __name__ == "__main__":
    unittest.main()
