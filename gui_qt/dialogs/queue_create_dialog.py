"""Dialog for creating persistent Ren'Py background queue jobs (#721)."""
from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHeaderView,
    QLabel,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from execution.queue_contracts import QueueError, QueueMode
from execution.queue_view_model import MODE_LABELS
from execution.queue_worker import QueueService
from gui_qt.user_copy import QUEUE_CREATE_COPY
from gui_qt.widgets.games_registry_view import RegistryRow
from gui_qt.widgets.widget_helpers import NoWheelComboBox, message_box_warning


class QueueCreateDialog(QDialog):
    """Create a multi-project queue job for the selected Ren'Py rows (no writeback)."""

    def __init__(
        self,
        rows: Sequence[RegistryRow],
        *,
        workspace_root: Path | None = None,
        queue_db_path: Path | str | None = None,
        available_profiles: Sequence[str] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("queue_create_dialog")
        self.setWindowTitle(QUEUE_CREATE_COPY["title"])
        self.resize(740, 560)

        self._rows = list(rows)
        self._workspace_root = Path(workspace_root) if workspace_root is not None else None
        self._queue_db_path = Path(queue_db_path) if queue_db_path is not None else None
        self.created_job_id: str = ""
        self.created_snapshot: dict | None = None

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        banner = QLabel(QUEUE_CREATE_COPY["no_writeback_banner"])
        banner.setObjectName("config_hint_label")
        banner.setWordWrap(True)
        layout.addWidget(banner)

        form = QFormLayout()
        form.setSpacing(8)

        self._mode_combo = NoWheelComboBox()
        self._mode_combo.setObjectName("queue_create_mode_combo")
        for mode in (
            QueueMode.PREPARE_AND_TRANSLATE,
            QueueMode.PREPARE_ONLY,
            QueueMode.TRANSLATE_ONLY,
            QueueMode.CHECK_ONLY,
        ):
            self._mode_combo.addItem(MODE_LABELS[mode.value], mode.value)
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        form.addRow(QUEUE_CREATE_COPY["mode_label"], self._mode_combo)

        self._model_combo = NoWheelComboBox()
        self._model_combo.setObjectName("queue_create_model_combo")
        self._model_combo.setEditable(True)
        self._model_combo.addItem("（使用项目 / 默认配置）", "")
        for prof in available_profiles:
            clean = str(prof or "").strip()
            if clean:
                self._model_combo.addItem(clean, clean)
        form.addRow(QUEUE_CREATE_COPY["model_label"], self._model_combo)

        self._budget_edit = QLineEdit()
        self._budget_edit.setObjectName("queue_create_budget_edit")
        self._budget_edit.setPlaceholderText(QUEUE_CREATE_COPY["budget_placeholder"])
        form.addRow(QUEUE_CREATE_COPY["budget_label"], self._budget_edit)
        layout.addLayout(form)

        self._prepare_group = QGroupBox("预处理选项")
        self._prepare_group.setObjectName("queue_create_prepare_group")
        prep_layout = QVBoxLayout(self._prepare_group)
        prep_form = QFormLayout()

        self._local_only_checkbox = QCheckBox("仅执行离线预处理（禁用计费上下文步骤）")
        self._local_only_checkbox.setObjectName("queue_create_local_only")
        self._local_only_checkbox.setChecked(True)
        prep_layout.addWidget(self._local_only_checkbox)

        self._template_protection_combo = NoWheelComboBox()
        self._template_protection_combo.setObjectName("queue_create_template_protection")
        self._template_protection_combo.addItem("isolate（隔离已有手动译文）", "isolate")
        self._template_protection_combo.addItem("block（发现已有手动译文即阻断）", "block")
        prep_form.addRow("模板保护策略", self._template_protection_combo)
        prep_layout.addLayout(prep_form)

        self._enable_keywords_cb = QCheckBox("启用关键词同步（非离线模式可能计费）")
        self._enable_project_analysis_cb = QCheckBox("启用项目分析（非离线模式可能计费）")
        self._enable_source_index_cb = QCheckBox("启用源文索引初始化（embedding）")
        self._enable_rag_cb = QCheckBox("启用 RAG 初始化（embedding）")
        self._require_credentials_cb = QCheckBox("离线模式也要求凭证存在")
        for cb in (
            self._enable_keywords_cb,
            self._enable_project_analysis_cb,
            self._enable_source_index_cb,
            self._enable_rag_cb,
            self._require_credentials_cb,
        ):
            prep_layout.addWidget(cb)
        layout.addWidget(self._prepare_group)

        projects_label = QLabel(
            f"已选择 {len(self._rows)} 个 Ren'Py 项目（仅检查模式需填写每行绑定 run_id）："
        )
        projects_label.setObjectName("settings_inline_section_label")
        layout.addWidget(projects_label)

        self._table = QTableWidget(len(self._rows), 4)
        self._table.setObjectName("queue_create_projects_table")
        self._table.setHorizontalHeaderLabels(["项目", "ID", "路径", "绑定 run_id"])
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setAlternatingRowColors(True)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Interactive)
        self._table.setColumnWidth(3, 180)
        for row_idx, row in enumerate(self._rows):
            for col_idx, text in enumerate(
                (row.name or row.project_id, row.project_id or "—", row.work_dir or row.path)
            ):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self._table.setItem(row_idx, col_idx, item)
            run_id_item = QTableWidgetItem("")
            run_id_item.setToolTip("仅检查模式必须填写明确的 durable Sync run_id（禁用 latest）")
            self._table.setItem(row_idx, 3, run_id_item)
        layout.addWidget(self._table, 1)

        self._start_immediately_cb = QCheckBox(QUEUE_CREATE_COPY["start_immediately"])
        self._start_immediately_cb.setObjectName("queue_create_start_immediately")
        self._start_immediately_cb.setChecked(False)
        layout.addWidget(self._start_immediately_cb)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setText(QUEUE_CREATE_COPY["submit"])
        buttons.accepted.connect(self._on_submit)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._on_mode_changed()

    def _selected_mode(self) -> str:
        return str(self._mode_combo.currentData() or QueueMode.PREPARE_AND_TRANSLATE.value)

    def _selected_model_override(self) -> str:
        idx = self._model_combo.currentIndex()
        text = self._model_combo.currentText().strip()
        if idx == 0 and text == str(self._model_combo.itemText(0)).strip():
            return ""
        data = self._model_combo.itemData(idx) if idx >= 0 else None
        if isinstance(data, str) and data.strip() and text == self._model_combo.itemText(idx).strip():
            return data.strip()
        return text

    def _on_mode_changed(self) -> None:
        mode = self._selected_mode()
        uses_prepare = mode in {
            QueueMode.PREPARE_ONLY.value,
            QueueMode.PREPARE_AND_TRANSLATE.value,
        }
        self._prepare_group.setEnabled(uses_prepare)
        is_check = mode == QueueMode.CHECK_ONLY.value
        self._table.setColumnHidden(3, not is_check)
        self._model_combo.setEnabled(mode in {
            QueueMode.TRANSLATE_ONLY.value,
            QueueMode.PREPARE_AND_TRANSLATE.value,
        })

    def _collect_options(self) -> tuple[dict | None, str]:
        budget_raw = self._budget_edit.text().strip()
        budget_usd: float | None = None
        if budget_raw:
            try:
                budget_usd = float(budget_raw)
            except ValueError:
                return None, QUEUE_CREATE_COPY["invalid_budget"]
            if not math.isfinite(budget_usd) or budget_usd <= 0:
                return None, QUEUE_CREATE_COPY["invalid_budget"]
        options: dict = {
            "prepare": {
                "local_only": bool(self._local_only_checkbox.isChecked()),
                "template_protection": str(
                    self._template_protection_combo.currentData() or "isolate"
                ),
                "enable_keywords": bool(self._enable_keywords_cb.isChecked()),
                "enable_project_analysis": bool(self._enable_project_analysis_cb.isChecked()),
                "enable_source_index": bool(self._enable_source_index_cb.isChecked()),
                "enable_rag": bool(self._enable_rag_cb.isChecked()),
                "require_credentials": bool(self._require_credentials_cb.isChecked()),
            }
        }
        model_override = self._selected_model_override()
        if model_override and self._model_combo.isEnabled():
            options["model_override"] = model_override
        if budget_usd is not None:
            options["budget_usd"] = budget_usd
        return options, ""

    def _on_submit(self) -> None:
        if not self._rows:
            message_box_warning(self, QUEUE_CREATE_COPY["title"], QUEUE_CREATE_COPY["no_projects"])
            return
        options, err = self._collect_options()
        if err or options is None:
            message_box_warning(self, QUEUE_CREATE_COPY["title"], err or QUEUE_CREATE_COPY["invalid_budget"])
            return
        mode = self._selected_mode()
        bound_run_ids: list[str] = []
        if mode == QueueMode.CHECK_ONLY.value:
            for row_idx in range(len(self._rows)):
                item = self._table.item(row_idx, 3)
                rid = item.text().strip() if item is not None else ""
                if not rid or rid.lower() in {"latest", "--latest"}:
                    message_box_warning(
                        self,
                        QUEUE_CREATE_COPY["title"],
                        QUEUE_CREATE_COPY["missing_bound_run_id"],
                    )
                    return
                bound_run_ids.append(rid)

        use_ids = (
            self._workspace_root is not None
            and all(bool(r.project_id) for r in self._rows)
        )
        kwargs: dict = {
            "mode": mode,
            "options": options,
            "bound_run_ids": bound_run_ids,
        }
        if use_ids:
            kwargs["project_ids"] = [r.project_id for r in self._rows]
            kwargs["workspace"] = self._workspace_root
        else:
            kwargs["project_roots"] = [r.work_dir or r.path for r in self._rows]

        try:
            service = QueueService(db_path=self._queue_db_path)
            snapshot = service.create_job(**kwargs)
            job_id = str(snapshot.get("job_id") or "")
            if self._start_immediately_cb.isChecked() and job_id:
                snapshot = service.start_job(job_id)
        except (QueueError, OSError, ValueError) as exc:
            message_box_warning(self, QUEUE_CREATE_COPY["title"], str(exc))
            return

        self.created_job_id = str(snapshot.get("job_id") or "")
        self.created_snapshot = dict(snapshot)
        self.accept()
