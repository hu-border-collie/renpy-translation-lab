"""Focused MV material setup; saves settings, then delegates checks to doctor."""

from __future__ import annotations

import copy
from pathlib import Path

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from engine_adapters.mv_compatibility import (
    export_mv_compatibility_package,
    inspect_mv_compatibility,
)
from engine_adapters.project_config import resolve_project_configuration
from engine_adapters.project_setup import build_mv_setup_config, mv_project_setup_status
from gui_qt.user_copy import MV_PROJECT_COPY, mv_compatibility_status_label
from gui_qt.widgets.widget_helpers import (
    add_dialog_footer,
    configure_dialog_accessibility,
    configure_dialog_layout,
    mark_primary_button,
)


class MvProjectSetupDialog(QDialog):
    """Collect explicit source/window choices and run read-only compatibility checks."""

    def __init__(self, parent=None, *, config: dict, config_file: str | Path, target_root: str):
        super().__init__(parent)
        self.config_file = Path(config_file)
        self._raw_config = copy.deepcopy(dict(config))
        self._raw_target_root = str(target_root or "")
        self.config = resolve_project_configuration(
            {**config, "engine": "rpgmaker_mv"}, self.config_file
        )
        self.config["game_root"] = target_root
        self.config = resolve_project_configuration(self.config, self.config_file)
        self.setup = mv_project_setup_status(self.config, self.config_file)
        self._result_config = None
        self._last_compatibility_report: dict | None = None
        self.setWindowTitle(MV_PROJECT_COPY["setup_title"])
        self.setObjectName("mv_project_setup_dialog")
        self.setMinimumWidth(680)
        layout = QVBoxLayout(self)
        configure_dialog_layout(layout)
        hint = QLabel(MV_PROJECT_COPY["setup_message"])
        hint.setWordWrap(True)
        layout.addWidget(hint)
        form = QFormLayout()
        self.target_edit = QLineEdit(self.setup["target_root"])
        self.target_edit.setObjectName("mv_setup_target")
        self.target_edit.setReadOnly(True)
        form.addRow(MV_PROJECT_COPY["setup_target"], self.target_edit)
        self.source_edit = QLineEdit(self.setup["source_root"] or self.setup["source_suggestion"])
        self.source_edit.setObjectName("mv_setup_source")
        self.source_edit.setToolTip(MV_PROJECT_COPY["setup_source_hint"])
        form.addRow(
            MV_PROJECT_COPY["setup_source"], self._browse_row(self.source_edit, self._browse_source)
        )
        self.window_edit = QLineEdit(self.setup["support_window_file"])
        self.window_edit.setObjectName("mv_setup_window")
        self.window_edit.setToolTip(MV_PROJECT_COPY["setup_window_hint"])
        form.addRow(
            MV_PROJECT_COPY["setup_window"], self._browse_row(self.window_edit, self._browse_window)
        )
        layout.addLayout(form)
        for text in (
            MV_PROJECT_COPY["setup_window_hint"],
            MV_PROJECT_COPY[
                "setup_selected_scope" if self.setup["scope"] == "selected" else "setup_full_scope"
            ],
        ):
            label = QLabel(text)
            label.setWordWrap(True)
            layout.addWidget(label)

        compat_group = QGroupBox(MV_PROJECT_COPY["compat_dialog_section"])
        compat_layout = QVBoxLayout(compat_group)
        compat_buttons = QHBoxLayout()
        self.inspect_compat_btn = QPushButton(MV_PROJECT_COPY["compat_inspect"])
        self.inspect_compat_btn.setObjectName("mv_setup_inspect_compat_btn")
        self.inspect_compat_btn.setToolTip(MV_PROJECT_COPY["compat_inspect_tip"])
        self.inspect_compat_btn.clicked.connect(self.inspect_compatibility)
        compat_buttons.addWidget(self.inspect_compat_btn)
        self.export_compat_btn = QPushButton(MV_PROJECT_COPY["compat_export"])
        self.export_compat_btn.setObjectName("mv_setup_export_compat_btn")
        self.export_compat_btn.setToolTip(MV_PROJECT_COPY["compat_export_tip"])
        self.export_compat_btn.clicked.connect(self._browse_and_export_compatibility)
        compat_buttons.addWidget(self.export_compat_btn)
        compat_buttons.addStretch(1)
        compat_layout.addLayout(compat_buttons)
        self.compat_summary_label = QLabel(MV_PROJECT_COPY["compat_empty_hint"])
        self.compat_summary_label.setObjectName("mv_setup_compat_summary")
        self.compat_summary_label.setWordWrap(True)
        compat_layout.addWidget(self.compat_summary_label)
        self.compat_details_view = QPlainTextEdit()
        self.compat_details_view.setObjectName("mv_setup_compat_details")
        self.compat_details_view.setReadOnly(True)
        self.compat_details_view.setMaximumHeight(160)
        compat_layout.addWidget(self.compat_details_view)
        compat_notice = QLabel(MV_PROJECT_COPY["compat_draft_notice"])
        compat_notice.setWordWrap(True)
        compat_layout.addWidget(compat_notice)
        layout.addWidget(compat_group)

        self.error_label = QLabel()
        self.error_label.setObjectName("mv_setup_error")
        self.error_label.setWordWrap(True)
        layout.addWidget(self.error_label)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        save_btn = self.buttons.button(QDialogButtonBox.StandardButton.Save)
        save_btn.setText(MV_PROJECT_COPY["setup_save"])
        mark_primary_button(save_btn)
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        self.buttons.accepted.connect(self._on_save)
        self.buttons.rejected.connect(self.reject)
        self.target_edit.setAccessibleName(MV_PROJECT_COPY["setup_target"])
        self.source_edit.setAccessibleName(MV_PROJECT_COPY["setup_source"])
        self.window_edit.setAccessibleName(MV_PROJECT_COPY["setup_window"])
        self.compat_details_view.setAccessibleName(MV_PROJECT_COPY["compat_dialog_section"])
        add_dialog_footer(layout, self.buttons)
        configure_dialog_accessibility(
            self,
            default_button=save_btn,
            initial_focus=self.source_edit,
        )

    def result_config(self) -> dict | None:
        return self._result_config

    def last_compatibility_report(self) -> dict | None:
        """Return the latest in-memory compatibility report, if inspected."""
        return self._last_compatibility_report

    def inspect_compatibility(self) -> dict | None:
        """Run the shared read-only static MV compatibility investigation."""
        inspect_root = self.source_edit.text().strip() or self.target_edit.text().strip()
        approved_window = self.window_edit.text().strip()
        try:
            report = inspect_mv_compatibility(
                inspect_root,
                approved_window_file=approved_window or None,
                config_file=self.config_file,
            )
        except (ValueError, OSError) as exc:
            self._last_compatibility_report = None
            self.compat_summary_label.setText(str(exc))
            self.compat_details_view.setPlainText("")
            return None

        self._last_compatibility_report = report
        status = report["compatibility_status"]
        core = report["core_summary"]
        registry = report["plugins_registry"]
        summary_parts = [
            f"状态：{mv_compatibility_status_label(status)}（{status}）",
            f"核心：{core['present_count']}/{core['expected_count']}",
            f"版本：{core['resolved_version']}"
            + ("（冲突）" if core["version_conflict"] else ""),
            f"插件：{registry['valid_entry_count']}（启用 {registry['enabled_count']} / 禁用 {registry['disabled_count']}）",
        ]
        if report["engine_assessment"]["mv_mz_mixed"]:
            summary_parts.append("检测到 MV/MZ 混用")
        self.compat_summary_label.setText("；".join(summary_parts))

        detail_lines = [f"内容根：{report['content_root']}"]
        diff = report.get("approved_window_diff")
        if isinstance(diff, dict):
            counts = diff["summary_counts"]
            detail_lines.append(
                f"与已批准窗口差异：未变更 {counts['unchanged']}，"
                f"内容变化 {counts['changed']}，新增 {counts['added']}，"
                f"移除 {counts['removed']}，疑似改名 {counts['renamed']}"
            )
        for finding in report.get("findings") or []:
            loc = finding.get("file_rel_path") or "-"
            if finding.get("line") is not None:
                loc = f"{loc}:L{finding['line']}"
            detail_lines.append(
                f"[{finding['severity']}] {finding['code']} ({loc}): {finding['message']}"
            )
        self.compat_details_view.setPlainText("\n".join(detail_lines))
        return report

    def export_compatibility_package(self, output_dir: str | Path) -> dict[str, str] | None:
        """Refresh investigation and export report/draft/checklist without filling approval."""
        report = self.inspect_compatibility()
        if report is None:
            return None
        protected = [
            self._raw_target_root,
            self.source_edit.text().strip(),
            self.target_edit.text().strip(),
            self.window_edit.text().strip(),
        ]
        try:
            artifacts = export_mv_compatibility_package(
                report,
                output_dir,
                protected_paths=[item for item in protected if item],
                config_file=self.config_file,
                raw_config=self._raw_config,
            )
        except (ValueError, OSError) as exc:
            self.error_label.setText(str(exc))
            return None
        self.error_label.setText("")
        self.compat_summary_label.setText(
            MV_PROJECT_COPY["compat_export_done"].format(export_dir=artifacts["export_dir"])
        )
        return artifacts

    def _browse_and_export_compatibility(self) -> None:
        path = QFileDialog.getExistingDirectory(self, MV_PROJECT_COPY["compat_export_title"])
        if path:
            self.export_compatibility_package(path)

    def _browse_row(self, edit, callback):
        host = QWidget()
        row = QHBoxLayout(host)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(edit, 1)
        button = QPushButton("浏览…")
        button.clicked.connect(callback)
        row.addWidget(button)
        return host

    def _browse_source(self):
        path = QFileDialog.getExistingDirectory(
            self, MV_PROJECT_COPY["setup_source"], self.source_edit.text()
        )
        if path:
            self.source_edit.setText(path)

    def _browse_window(self):
        path, _ = QFileDialog.getOpenFileName(
            self, MV_PROJECT_COPY["setup_window"], self.window_edit.text(), "JSON (*.json)"
        )
        if path:
            self.window_edit.setText(path)

    def _on_save(self):
        try:
            self._result_config = build_mv_setup_config(
                self.config,
                self.config_file,
                target_root=self.target_edit.text().strip(),
                source_root=self.source_edit.text().strip(),
                support_window_file=self.window_edit.text().strip(),
            )
        except (ValueError, OSError) as exc:
            self.error_label.setText(str(exc))
            return
        self.accept()
