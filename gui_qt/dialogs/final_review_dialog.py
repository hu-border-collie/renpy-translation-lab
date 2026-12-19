"""Human selection dialog for final-review findings."""
from __future__ import annotations

from typing import Mapping, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QDialogButtonBox, QLabel, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from quality_review.final_review import REVISION_STATE_APPLIED, SELECTION_STATE_SELECTED
from gui_qt.widgets.widget_helpers import (
    add_dialog_footer,
    configure_dialog_accessibility,
    configure_dialog_layout,
    mark_primary_button,
)


class FinalReviewFindingsDialog(QDialog):
    def __init__(self, findings: Sequence[Mapping[str, object]], parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("选择需要订正的问题")
        self.resize(1100, 620)
        layout = QVBoxLayout(self)
        configure_dialog_layout(layout)
        hint = QLabel("最终审校默认只报告。勾选的问题会先生成订正预览；此操作不会修改 .rpy 文件。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.table = QTableWidget(0, 7)
        self.table.setAccessibleName("最终审校问题表")
        self.table.setHorizontalHeaderLabels(["选择", "严重度", "类型", "文件", "当前译文", "建议译文", "原因"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setWordWrap(True)
        self._finding_ids: list[str] = []
        for finding in findings:
            if not str(finding.get("suggested_revision") or "").strip():
                continue
            if str(finding.get("revision_state") or "") == REVISION_STATE_APPLIED:
                continue
            row = self.table.rowCount()
            self.table.insertRow(row)
            finding_id = str(finding.get("finding_id") or "")
            self._finding_ids.append(finding_id)
            check = QTableWidgetItem()
            check.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            check.setCheckState(
                Qt.CheckState.Checked
                if finding.get("selection_state") == SELECTION_STATE_SELECTED
                else Qt.CheckState.Unchecked
            )
            self.table.setItem(row, 0, check)
            values = (
                finding.get("severity"), finding.get("finding_type"), finding.get("file_rel_path"),
                finding.get("current_translation"), finding.get("suggested_revision"), finding.get("reason"),
            )
            for column, value in enumerate(values, start=1):
                item = QTableWidgetItem(str(value or ""))
                item.setToolTip(str(value or ""))
                self.table.setItem(row, column, item)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self._ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self._ok_button.setText("生成订正预览")
        mark_primary_button(self._ok_button)
        cancel_btn = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel_btn is not None:
            cancel_btn.setText("取消")
        buttons.accepted.connect(self._accept_selection)
        buttons.rejected.connect(self.reject)
        add_dialog_footer(layout, buttons)
        configure_dialog_accessibility(
            self,
            default_button=self._ok_button,
            initial_focus=self.table,
        )
        self.table.itemChanged.connect(self._sync_accept_enabled)
        self._sync_accept_enabled()

    def _accept_selection(self) -> None:
        if self.selected_finding_ids():
            self.accept()

    def _sync_accept_enabled(self, *_args) -> None:
        self._ok_button.setEnabled(bool(self.selected_finding_ids()))

    def selected_finding_ids(self) -> list[str]:
        return [finding_id for row, finding_id in enumerate(self._finding_ids)
                if self.table.item(row, 0).checkState() == Qt.CheckState.Checked]
