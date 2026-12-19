"""Dialog for reviewing and merging keyword candidates into glossary.json."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from quality_review import keyword_glossary_merge as merge_mod
from gui_qt.widgets.widget_helpers import (
    add_dialog_footer,
    bind_label_buddy,
    configure_dialog_accessibility,
    configure_dialog_layout,
    mark_primary_button,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gui_qt.reports.keyword_merge_report import format_merge_preview_text
from gui_qt.appearance.theme import current_theme_tokens
from gui_qt.appearance.theme_tokens import tokens_for_theme
from gui_qt.user_copy import (
    KEYWORD_CANDIDATE_COPY,
    KEYWORD_CATEGORY_LABELS,
    KEYWORD_GLOSSARY_SECTION_LABELS,
    KEYWORD_MERGE_TABLE_HEADERS,
)
from gui_qt.widgets.widget_helpers import message_box_information, message_box_question, message_box_warning


@dataclass(frozen=True)
class KeywordMergeDialogResult:
    summary: merge_mod.MergeSummary
    dry_run: bool


class KeywordMergeDialog(QDialog):
    def __init__(
        self,
        parent: QWidget | None,
        *,
        rows: list[merge_mod.CandidateMergeRow],
        candidates_path: str,
        glossary_path: str,
        candidates: list[dict],
        min_confidence: float = 0.0,
        pre_write_check: Callable[[], str] | None = None,
        editable_review: bool = False,
        macro_setting_text: str = '',
    ):
        super().__init__(parent)
        self.setWindowTitle(KEYWORD_CANDIDATE_COPY["merge_dialog_title"])
        self.setModal(True)
        self.resize(960, 640)
        self._rows = list(rows)
        self._candidates = list(candidates)
        self._candidates_path = candidates_path
        self._glossary_path = glossary_path
        self._min_confidence = min_confidence
        self._editable_review = editable_review or any('decision' in row for row in candidates)
        self._macro_setting_text = macro_setting_text
        self._homonym_counts = merge_mod._homonym_entry_counts(self._candidates)
        self._glossary = merge_mod.load_glossary_file(glossary_path) if self._editable_review else {}
        # #539: the coordinator re-checks its project/glossary context right
        # before the write, so a review opened against a previous target can
        # never be applied after a project switch or a retarget.
        self._pre_write_check = pre_write_check
        self._result: KeywordMergeDialogResult | None = None

        layout = QVBoxLayout(self)
        configure_dialog_layout(layout)

        hint = QLabel(
            "请勾选要写入术语表的候选，确认前可用「预览写入」查看结果；"
            "预览和取消都不会修改 glossary.json。"
            "默认不勾选疑似 Ren'Py 启动器/UI 噪音项、"
            "历史译法冲突、保留不译或无证据的条目；与 macro_setting 或现有 glossary 冲突的条目会以红色提示。"
        )
        hint.setWordWrap(True)
        if self._editable_review:
            hint.setText(KEYWORD_CANDIDATE_COPY['editable_review_hint'])
        layout.addWidget(hint)

        paths = QLabel(
            f"候选文件（{KEYWORD_CANDIDATE_COPY['format_name']}）：{candidates_path}\n"
            f"术语表目标：{glossary_path}"
        )
        paths.setWordWrap(True)
        paths.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(paths)

        selection_row = QHBoxLayout()
        select_all_btn = QPushButton("全选")
        select_all_btn.clicked.connect(self._select_all)
        selection_row.addWidget(select_all_btn)
        select_none_btn = QPushButton("全不选")
        select_none_btn.clicked.connect(self._select_none)
        selection_row.addWidget(select_none_btn)
        invert_btn = QPushButton("反选")
        invert_btn.clicked.connect(self._invert_selection)
        selection_row.addWidget(invert_btn)
        selection_row.addStretch(1)
        self.overwrite_check = QCheckBox("覆盖已有 glossary 冲突项")
        selection_row.addWidget(self.overwrite_check)
        self.overwrite_check.toggled.connect(self._refresh_preview)
        layout.addLayout(selection_row)

        headers = list(KEYWORD_MERGE_TABLE_HEADERS)
        if self._editable_review:
            headers.append(KEYWORD_CANDIDATE_COPY['decision_title'])
        self.table = QTableWidget(0, len(headers))
        self.table.setObjectName("keyword_merge_table")
        self.table.setAccessibleName("术语候选合并表")
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.EditKeyPressed
                                   if self._editable_review else QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        if header is not None:
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
            header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
            for column in (3, 4, 5):
                header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
            header.setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)
        self._populate_table()
        layout.addWidget(self.table, 1)

        preview_label = QLabel("预览摘要：")
        layout.addWidget(preview_label)
        self.preview_view = QPlainTextEdit()
        bind_label_buddy(preview_label, self.preview_view, accessible_name="合并预览摘要")
        self.preview_view.setReadOnly(True)
        self.preview_view.setMaximumHeight(120)
        layout.addWidget(self.preview_view)

        buttons = QDialogButtonBox()
        preview_btn = buttons.addButton("预览写入", QDialogButtonBox.ButtonRole.ActionRole)
        write_btn = buttons.addButton("确认合并到术语表", QDialogButtonBox.ButtonRole.AcceptRole)
        cancel_btn = buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        if preview_btn is not None:
            preview_btn.clicked.connect(self._on_preview)
        if write_btn is not None:
            mark_primary_button(write_btn)
            write_btn.clicked.connect(self._on_write)
        if cancel_btn is not None:
            cancel_btn.clicked.connect(self.reject)
        add_dialog_footer(layout, buttons)
        configure_dialog_accessibility(
            self,
            default_button=write_btn,
            initial_focus=self.table,
        )

        self.table.itemChanged.connect(self._on_item_changed)
        self._refresh_preview()

    @property
    def result(self) -> KeywordMergeDialogResult | None:
        return self._result

    def _populate_table(self) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(len(self._rows))
        warn_color = QBrush(QColor(current_theme_tokens(self)["badge_warning_fg"]))
        for table_row, row in enumerate(self._rows):
            check_item = QTableWidgetItem()
            check_item.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsSelectable,
            )
            check_item.setCheckState(
                Qt.CheckState.Checked if row.default_checked else Qt.CheckState.Unchecked,
            )
            check_item.setData(Qt.ItemDataRole.UserRole, row.index)
            self.table.setItem(table_row, 0, check_item)

            source = row.action.source or str(row.candidate.get("source") or "").strip()
            target = row.action.target or str(row.candidate.get("suggested_target") or "").strip()
            category = str(row.candidate.get("category") or "other").strip()
            try:
                confidence = float(row.candidate.get("confidence") or 0.0)
            except (TypeError, ValueError):
                confidence = 0.0
            section = row.action.section or "-"
            history_text = merge_mod.format_history_evidence_preview(row.candidate)
            warning_text = "；".join(row.warnings)

            for column, value in enumerate(
                (
                    source,
                    target,
                    KEYWORD_CATEGORY_LABELS.get(category, category),
                    f"{confidence:.2f}",
                    KEYWORD_GLOSSARY_SECTION_LABELS.get(section, section),
                    history_text,
                    warning_text,
                ),
                start=1,
            ):
                item = QTableWidgetItem(value)
                if self._editable_review and column != 2:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if column == 6 and row.candidate.get('candidate_origin') == 'sugarcube_codex':
                    item.setText(self._codex_evidence_label(row.candidate))
                    item.setToolTip(self._codex_evidence_tooltip(row.candidate))
                elif column == 6 and isinstance(row.candidate.get('passage_count'), int):
                    item.setText(KEYWORD_CANDIDATE_COPY['passage_evidence'].format(count=row.candidate['passage_count']))
                    item.setToolTip(str(row.candidate.get('evidence') or ''))
                if row.warnings:
                    item.setForeground(warn_color)
                self.table.setItem(table_row, column, item)
            if self._editable_review:
                decisions = QComboBox(self.table)
                for key in merge_mod.REVIEW_DECISIONS:
                    decisions.addItem(KEYWORD_CANDIDATE_COPY['decision_labels'][key], key)
                index = decisions.findData(merge_mod.candidate_review_decision(row.candidate))
                decisions.setCurrentIndex(max(index, 0))
                decisions.currentIndexChanged.connect(lambda _, row_number=table_row: self._on_decision_changed(row_number))
                self.table.setCellWidget(table_row, 8, decisions)
        self.table.blockSignals(False)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        # The table's styled Base follows the explicit application theme,
        # including when Windows uses the opposite native palette.
        self.table.ensurePolished()
        theme = "dark" if self.table.palette().base().color().lightness() < 128 else "light"
        warning = QBrush(QColor(tokens_for_theme(theme)["badge_warning_fg"]))
        for table_row, row in enumerate(self._rows):
            if row.warnings:
                for column in range(1, 8):
                    self.table.item(table_row, column).setForeground(warning)

    def _selected_indices(self) -> set[int]:
        selected: set[int] = set()
        for table_row in range(self.table.rowCount()):
            item = self.table.item(table_row, 0)
            if item is None:
                continue
            if item.checkState() == Qt.CheckState.Checked:
                index = item.data(Qt.ItemDataRole.UserRole)
                if isinstance(index, int):
                    selected.add(index)
        return selected

    def _refresh_preview(self) -> None:
        counts = merge_mod.preview_selected_merge_actions(
            self._rows,
            self._selected_indices(),
            overwrite=self.overwrite_check.isChecked(),
        )
        self.preview_view.setPlainText(
            format_merge_preview_text(
                counts,
                overwrite=self.overwrite_check.isChecked(),
            )
        )

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == 0:
            self._refresh_preview()
        elif self._editable_review and item.column() == 2:
            row = item.row()
            decision = 'translate' if item.text().strip() else 'pending'
            combo = self.table.cellWidget(row, 8)
            combo.blockSignals(True)
            combo.setCurrentIndex(combo.findData(decision))
            combo.blockSignals(False)
            self._on_decision_changed(row)

    @staticmethod
    def _codex_evidence_label(candidate: dict) -> str:
        scope = candidate.get("entry_scope") if isinstance(candidate.get("entry_scope"), dict) else {}
        passage_name = str(scope.get("passage_name") or "").strip() or "?"
        role = str(candidate.get("term_role") or "").strip()
        relations = [
            str(rel.get("related_term") or "").strip()
            for rel in candidate.get("alias_relations") or []
            if isinstance(rel, dict) and str(rel.get("related_term") or "").strip()
        ]
        if role == "alias" and relations:
            return KEYWORD_CANDIDATE_COPY["codex_alias_evidence"].format(
                passage=passage_name, related=" / ".join(dict.fromkeys(relations)),
            )
        if role == "index_label":
            return KEYWORD_CANDIDATE_COPY["codex_index_evidence"].format(passage=passage_name)
        return KEYWORD_CANDIDATE_COPY["codex_entry_evidence"].format(passage=passage_name)

    @staticmethod
    def _codex_evidence_tooltip(candidate: dict) -> str:
        scope = candidate.get("entry_scope") if isinstance(candidate.get("entry_scope"), dict) else {}
        entry_id = str(candidate.get("entry_id") or scope.get("entry_id") or "").strip()
        passage_name = str(scope.get("passage_name") or "").strip()
        headword = str(scope.get("headword") or "").strip()
        lines = []
        if passage_name or entry_id:
            lines.append(f"条目：{passage_name or '?'} [{entry_id or '?'}]")
        if headword:
            lines.append(f"词头：{headword}")
        for rel in candidate.get("alias_relations") or []:
            if not isinstance(rel, dict):
                continue
            related = str(rel.get("related_term") or "").strip()
            rel_kind = str(rel.get("relation") or "").strip()
            rel_ev = str(rel.get("evidence") or "").strip()
            if related:
                lines.append(f"关系：{related} ({rel_kind}) {rel_ev}".strip())
        evidence = str(candidate.get("evidence") or "").strip()
        if evidence:
            lines.append(f"证据：{evidence}")
        return "\n".join(lines)

    def _on_decision_changed(self, table_row: int) -> None:
        decision = self.table.cellWidget(table_row, 8).currentData()
        index = self._rows[table_row].index
        target = self.table.item(table_row, 2).text()
        candidate = {**self._candidates[index], 'decision': decision, 'suggested_target': target}
        self._candidates[index] = candidate
        updated = merge_mod.build_candidate_merge_rows(
            [candidate], self._glossary, min_confidence=self._min_confidence,
            macro_setting_text=self._macro_setting_text,
            homonym_counts=self._homonym_counts,
        )[0]
        self._rows[table_row] = replace(updated, index=index)
        self.table.blockSignals(True)
        self.table.item(table_row, 0).setCheckState(
            Qt.CheckState.Checked if merge_mod.classify_candidate_entry(candidate) else Qt.CheckState.Unchecked,
        )
        self.table.item(table_row, 5).setText(KEYWORD_GLOSSARY_SECTION_LABELS.get(updated.action.section, '-'))
        self.table.item(table_row, 7).setText('；'.join(updated.warnings))
        color = QBrush(QColor(current_theme_tokens(self)["badge_warning_fg"])) if updated.warnings else QBrush()
        for column in range(1, 8):
            self.table.item(table_row, column).setForeground(color)
        self.table.blockSignals(False)
        self._refresh_preview()

    def _select_all(self) -> None:
        self._set_all_checks(Qt.CheckState.Checked)

    def _select_none(self) -> None:
        self._set_all_checks(Qt.CheckState.Unchecked)

    def _invert_selection(self) -> None:
        self.table.blockSignals(True)
        for table_row in range(self.table.rowCount()):
            item = self.table.item(table_row, 0)
            if item is None:
                continue
            item.setCheckState(
                Qt.CheckState.Unchecked
                if item.checkState() == Qt.CheckState.Checked
                else Qt.CheckState.Checked
            )
        self.table.blockSignals(False)
        self._refresh_preview()

    def _set_all_checks(self, state: Qt.CheckState) -> None:
        self.table.blockSignals(True)
        for table_row in range(self.table.rowCount()):
            item = self.table.item(table_row, 0)
            if item is not None:
                item.setCheckState(state)
        self.table.blockSignals(False)
        self._refresh_preview()

    def _run_merge(self, *, dry_run: bool) -> merge_mod.MergeSummary:
        return merge_mod.merge_selected_candidates(
            self._candidates,
            self._selected_indices(),
            self._glossary_path,
            candidates_path=self._candidates_path,
            dry_run=dry_run,
            overwrite=self.overwrite_check.isChecked(),
            min_confidence=self._min_confidence,
        )

    def _on_preview(self) -> None:
        if not self._selected_indices():
            message_box_information(self, "未选择候选", "请至少勾选一条候选再预览。")
            return
        summary = self._run_merge(dry_run=True)
        self.preview_view.setPlainText("\n".join(summary.preview_lines[:40]))
        self._result = KeywordMergeDialogResult(summary=summary, dry_run=True)

    def _on_write(self) -> None:
        if not self._selected_indices():
            message_box_information(self, "未选择候选", "请至少勾选一条候选再写入。")
            return
        counts = merge_mod.preview_selected_merge_actions(
            self._rows,
            self._selected_indices(),
            overwrite=self.overwrite_check.isChecked(),
        )
        if counts.get("accept", 0) + counts.get("overwrite", 0) <= 0:
            message_box_warning(
                self,
                "没有可写入项",
                "当前勾选项均会被跳过（重复、冲突或未启用覆盖）。请调整勾选或启用覆盖。",
            )
            return
        confirm = message_box_question(
            self,
            "确认合并到术语表",
            (
                f"将把 {counts.get('accept', 0)} 条新增、"
                f"{counts.get('overwrite', 0)} 条覆盖写入术语表：\n{self._glossary_path}\n\n"
                "写入前会自动备份 glossary.json。是否继续？"
            ),
            yes_text="合并",
            no_text="取消",
            default="yes",
        )
        if confirm != "yes":
            return
        if self._pre_write_check is not None:
            stale_reason = self._pre_write_check()
            if stale_reason:
                # The review was opened against another project / glossary
                # target; refuse the write instead of applying a late result.
                message_box_warning(
                    self,
                    KEYWORD_CANDIDATE_COPY["stale_title"],
                    stale_reason,
                )
                return
        summary = self._run_merge(dry_run=False)
        self._result = KeywordMergeDialogResult(summary=summary, dry_run=False)
        self.accept()
