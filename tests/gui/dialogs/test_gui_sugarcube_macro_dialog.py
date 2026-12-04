"""SugarCube macro editing, live preflight, and the context-library entry."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

from execution.sugarcube_macro import macro_workspace, save_macro_draft
from tests.support import gui_test_support

try:
    from PySide6.QtWidgets import QApplication, QDialog

    from gui_qt.app import MainWindow
    from gui_qt.dialogs.sugarcube_macro_dialog import SugarCubeMacroDialog, SugarCubeMacroOptionsDialog
    from gui_qt.workbench.context_library_page import ContextLibraryPage
    from gui_qt.workbench.page_contract import WorkbenchPageActions
except ImportError as exc:
    MainWindow = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@gui_test_support.skip_unless_gui(MainWindow is None, IMPORT_ERROR)
class SugarCubeMacroDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        self.config_file = root / 'translator_config.json'
        self.config = {'engine': 'sugarcube', 'game_root': str(root),
                       'sugarcube': {'source_html': 'source.html', 'output_html': 'zh.html'}}
        self.config_file.write_text(json.dumps(self.config), encoding='utf-8')
        self.workspace = macro_workspace(self.config, self.config_file)

    def test_context_library_routes_only_sugarcube_and_opens_existing_draft(self):
        page = ContextLibraryPage()
        self.addCleanup(page.deleteLater)
        handler = mock.Mock()
        page.set_action_callbacks(WorkbenchPageActions(action=handler))
        project = {'rag_enabled': False, 'source_index_enabled': False, 'game_root': str(self.config_file.parent)}
        page.set_context_status(**project, engine='rpgmaker_mv')
        self.assertTrue(page.sugarcube_macro_btn.isHidden())
        page.set_context_status(**project, engine='sugarcube')
        self.assertFalse(page.sugarcube_macro_btn.isHidden())
        page.sugarcube_macro_btn.click()
        handler.assert_called_once_with('sugarcube_macro')
        page.set_task_running(True)
        self.assertFalse(page.sugarcube_macro_btn.isEnabled())

        window = SimpleNamespace(state=SimpleNamespace(config_path=self.config_file),
                                 _active_project_engine=lambda: 'sugarcube', _run_project_analysis_command=mock.Mock())
        options = SugarCubeMacroOptionsDialog(self.workspace.draft)
        self.addCleanup(options.deleteLater)
        options.draft.setText(' notes/route-style.draft.md ')
        options.passage_fields[0].setText(' Canal Crossing ')
        options.passage_fields[2].setText('12')
        named_draft = self.workspace.draft.parents[1] / 'notes/route-style.draft.md'
        with (
            mock.patch('gui_qt.dialogs.sugarcube_macro_dialog.SugarCubeMacroOptionsDialog', return_value=options),
            mock.patch.object(options, 'exec', return_value=QDialog.DialogCode.Accepted),
        ):
            MainWindow._open_sugarcube_macro_draft(window)
        self.assertEqual(window._run_project_analysis_command.call_args.args[:2], (
            'sugarcube_macro_draft', ['sugarcube-macro-draft', '--non-interactive', '--draft', str(named_draft),
                                      '--passage', 'Canal Crossing', '--passage', '12'],
        ))
        self.assertEqual(window._sugarcube_macro_draft_path, str(named_draft))
        selected_workspace = macro_workspace(self.config, self.config_file, named_draft)
        save_macro_draft(selected_workspace, '# Macro Setting\nMira whispers.', None)
        with mock.patch('gui_qt.dialogs.sugarcube_macro_dialog.SugarCubeMacroDialog') as dialog:
            MainWindow._open_sugarcube_macro_draft(window, generate=False, draft_path=window._sugarcube_macro_draft_path)
            dialog.return_value.exec.assert_called_once_with()
            self.assertEqual(dialog.call_args.args[0]().draft, named_draft)
        window._run_project_analysis_command.assert_called_once()

    def test_live_overflow_save_and_explicit_publish_backup(self):
        save_macro_draft(self.workspace, '# Macro Setting\nMira whispers.', None)
        old = b'\xef\xbb\xbf# Old version\r\n'
        self.workspace.target.write_bytes(old)
        dialog = SugarCubeMacroDialog(lambda: self.workspace)
        self.addCleanup(dialog.deleteLater)
        self.assertIn('-# Old version', dialog.diff.toPlainText())
        dialog.editor.setPlainText('a' * 600)
        self.assertIn('超出', dialog.budget_label.text())
        self.assertFalse(dialog.publish_btn.isEnabled())
        dialog.save_btn.click()
        self.assertFalse(dialog.publish_btn.isEnabled())
        edited = '# Macro Setting\nMira speaks softly.'
        dialog.editor.setPlainText(edited)
        self.assertIn('先保存', dialog.budget_label.text())
        dialog.save_btn.click()
        self.assertTrue(dialog.publish_btn.isEnabled())
        with mock.patch('gui_qt.dialogs.sugarcube_macro_dialog.message_box_question', return_value='no'):
            dialog.publish_btn.click()
        self.assertEqual(self.workspace.target.read_bytes(), old)
        with (
            mock.patch('gui_qt.dialogs.sugarcube_macro_dialog.message_box_question', return_value='yes'),
            mock.patch('gui_qt.dialogs.sugarcube_macro_dialog.message_box_information') as result,
        ):
            dialog.publish_btn.click()
        self.assertEqual(self.workspace.target.read_text(encoding='utf-8'), edited + '\n')
        backups = list(self.workspace.target.parent.glob('macro_setting.md.bak-*'))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), old)
        self.assertIn(str(backups[0]), result.call_args.args[2])
