"""Editable draft, live budgeting and review-confirmed publication."""

from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
    QPushButton, QTabWidget, QVBoxLayout,
)

from execution.sugarcube_macro import preview_macro_draft, publish_macro_draft, review_macro_text, save_macro_draft
from foundation.atomic_io import AtomicWriteTransactionError
from gui_qt.appearance.motion import attach_tab_transition
from gui_qt.dialogs.project_analysis_review_dialog import UnifiedDiffHighlighter
from gui_qt.user_copy import SUGARCUBE_MACRO_COPY as COPY
from gui_qt.widgets.widget_helpers import (
    add_dialog_footer,
    configure_dialog_accessibility,
    configure_dialog_layout,
    make_dialog_footer_divider,
    mark_primary_button,
    message_box_information,
    message_box_question,
    message_box_warning,
)


class SugarCubeMacroOptionsDialog(QDialog):
    """Choose an optional project-local draft and up to three passage identifiers."""

    def __init__(self, default_draft, parent=None):
        super().__init__(parent)
        self.setWindowTitle(COPY['options_title'])
        layout = QFormLayout(self)
        configure_dialog_layout(layout)
        self.draft = QLineEdit()
        self.draft.setPlaceholderText(str(default_draft))
        layout.addRow(COPY['draft_path'], self.draft)
        self.passage_fields = [QLineEdit() for _ in range(3)]
        for number, field in enumerate(self.passage_fields, 1):
            layout.addRow(COPY['passage'].format(number=number), field)
        hint = QLabel(COPY['sample_hint'])
        hint.setWordWrap(True)
        layout.addRow(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok_btn.setText(COPY['options_open'])
        mark_primary_button(ok_btn)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('取消')
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.draft.setAccessibleName(COPY['draft_path'])
        for number, field in enumerate(self.passage_fields, 1):
            field.setAccessibleName(COPY['passage'].format(number=number))
        layout.addRow(make_dialog_footer_divider())
        layout.addRow(buttons)
        configure_dialog_accessibility(
            self,
            default_button=ok_btn,
            initial_focus=self.draft,
        )

    def selections(self):
        return self.draft.text().strip(), tuple(line for field in self.passage_fields if (line := field.text().strip()))


class SugarCubeMacroDialog(QDialog):
    """Edit a persisted draft and confirm its current diff before publishing."""

    def __init__(self, load_workspace, parent=None):
        super().__init__(parent)
        self._load_workspace = load_workspace
        self._workspace = load_workspace()
        self._preview = preview_macro_draft(self._workspace)
        self.setWindowTitle(COPY['title'])
        self.resize(850, 620)

        layout = QVBoxLayout(self)
        configure_dialog_layout(layout)
        location = QLabel(str(self._workspace.target))
        location.setWordWrap(True)
        layout.addWidget(location)
        self.budget_label = QLabel()
        self.budget_label.setWordWrap(True)
        layout.addWidget(self.budget_label)
        self.tabs = QTabWidget()
        self.editor = QPlainTextEdit(self._preview['draft'])
        self.tabs.addTab(self.editor, COPY['editor'])
        self.diff = QPlainTextEdit()
        self.diff.setReadOnly(True)
        self._diff_highlighter = UnifiedDiffHighlighter(self.diff.document(), theme_widget=self)
        self.tabs.addTab(self.diff, COPY['diff'])
        self.tabs.setCurrentWidget(self.diff)
        self.tabs.setAccessibleName("宏设置编辑与差异预览标签页")
        self.editor.setAccessibleName(COPY['editor'])
        self.diff.setAccessibleName(COPY['diff'])
        self._tab_transition = attach_tab_transition(self.tabs, host=self)
        layout.addWidget(self.tabs, 1)

        actions = QHBoxLayout()
        self.save_btn = QPushButton(COPY['save'])
        self.save_btn.clicked.connect(self._save)
        actions.addWidget(self.save_btn)
        actions.addStretch(1)
        self.publish_btn = QPushButton(COPY['publish'])
        mark_primary_button(self.publish_btn)
        self.publish_btn.clicked.connect(self._publish)
        actions.addWidget(self.publish_btn)
        close_btn = QPushButton('关闭')
        close_btn.clicked.connect(self.reject)
        actions.addWidget(close_btn)
        add_dialog_footer(layout, actions)
        configure_dialog_accessibility(
            self,
            default_button=self.publish_btn,
            initial_focus=self.editor,
        )
        self.editor.textChanged.connect(self._refresh)
        self._refresh()

    def _dirty(self):
        return self.editor.toPlainText().strip() != self._preview['draft'].strip()

    def _refresh(self):
        state = review_macro_text(self.editor.toPlainText(), self._preview['published'], self._workspace.budget)
        usage = state['budget']
        hints = [COPY['budget'].format_map(usage)]
        if state['status'] in {'over_budget', 'disabled', 'empty'}:
            hints.append(COPY[state['status']].format_map(usage))
        dirty = self._dirty()
        if dirty:
            hints.append(COPY['unsaved'])
        self.budget_label.setText('\n'.join(hints))
        self.diff.setPlainText(state['diff'] or COPY['no_diff'])
        self.save_btn.setEnabled(dirty)
        self.publish_btn.setEnabled(not dirty and state['can_publish'] and bool(state['diff']))

    def _current_workspace(self):
        workspace = self._load_workspace()
        if workspace != self._workspace:
            raise ValueError(COPY['stale'])
        return workspace

    def _save(self):
        try:
            workspace = self._current_workspace()
            save_macro_draft(workspace, self.editor.toPlainText(), self._preview['draft_sha256'])
            self._preview = preview_macro_draft(workspace)
            self._refresh()
            self.tabs.setCurrentWidget(self.diff)
        except (OSError, ValueError) as exc:
            message_box_warning(self, COPY['title'], str(exc))

    def _publish(self):
        if not self.publish_btn.isEnabled():
            return
        if message_box_question(
            self, COPY['title'], COPY['confirm'].format(target=self._workspace.target),
            yes_text=COPY['publish'], no_text='取消', default='no',
        ) != 'yes':
            return
        try:
            result = publish_macro_draft(self._current_workspace(), self._preview['review_sha256'])
        except (OSError, ValueError, AtomicWriteTransactionError) as exc:
            message_box_warning(self, COPY['title'], str(exc))
            return
        message = COPY['published'].format(target=result['target_path'])
        if result['backup_path']:
            message += '\n' + COPY['backup'].format(backup=result['backup_path'])
        message_box_information(self, COPY['title'], message)
        self.accept()

    def reject(self):
        if self._dirty() and message_box_question(
            self, COPY['title'], COPY['discard'], yes_text='放弃', no_text='继续编辑', default='no',
        ) != 'yes':
            return
        super().reject()
