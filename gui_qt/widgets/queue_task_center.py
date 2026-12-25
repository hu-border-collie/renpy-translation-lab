"""Task Center panel for managing persistent Ren'Py background queue jobs (#721).

Design invariants:
- Zero disk / SQLite I/O during ``__init__`` so cold-start performance is unaffected.
- Shares ``execution.queue_view_model`` with CLI ``queue-status --output json`` so
  labels, separated metric buckets, unknown-cost formatting, and allowed actions match.
- Strictly read-only with respect to game scripts: contains zero writeback buttons
  (no ``apply`` / ``work-apply`` / auto-publish).
- Independent of the workbench's currently active ``game_root``.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Mapping

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from execution.queue_contracts import TERMINAL_JOB_STATUSES, QueueError
from execution.queue_store import default_queue_db_path
from execution.queue_view_model import (
    format_count_value,
    job_status_label,
    mode_label,
    stage_name_label,
    stage_status_label,
    summarize_job_overview,
)
from execution.queue_worker import QueueService
from gui_qt.user_copy import QUEUE_TASK_CENTER_COPY
from gui_qt.widgets.widget_helpers import (
    NoWheelComboBox,
    message_box_question,
    message_box_warning,
)

_POLL_INTERVAL_MS = 2500
_MAX_LOG_TAIL_BYTES = 65536
_TERMINAL_JOB_STATUS_VALUES = frozenset(s.value for s in TERMINAL_JOB_STATUSES)

_ITEM_COLUMNS: tuple[str, ...] = (
    "顺序",
    "项目",
    "状态",
    "当前阶段",
    "就绪状态",
    "Run ID",
    "本轮处理",
    "历史复用",
    "有效译文",
    "失败",
    "未完成",
    "检查结论",
)

_STAGE_COLUMNS: tuple[str, ...] = (
    "阶段",
    "状态",
    "尝试次数",
    "Run ID",
    "错误码",
    "摘要 / 说明",
)


def _read_bounded_tail(path: Path | None, *, max_bytes: int = _MAX_LOG_TAIL_BYTES) -> str:
    if path is None or not path.is_file():
        return ""
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > max_bytes:
                handle.seek(size - max_bytes)
                raw = handle.read()
                prefix = f"…（已截断，仅显示末尾 {max_bytes} 字节）\n"
            else:
                raw = handle.read()
                prefix = ""
        return prefix + raw.decode("utf-8", errors="replace")
    except OSError as exc:
        return f"无法读取日志 {path}: {exc}"


class QueueTaskCenterPanel(QWidget):
    """GUI Task Center displaying and controlling persistent queue jobs."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        queue_db_path: Path | str | None = None,
        on_new_from_projects: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("queue_task_center_panel")
        self._queue_db_path: Path | None = (
            Path(queue_db_path) if queue_db_path is not None else None
        )
        self._on_new_from_projects = on_new_from_projects
        self._initialized = False
        self._shutdown_requested = False
        self._jobs: list[dict[str, Any]] = []
        self._current_snapshot: dict[str, Any] | None = None
        self._current_overview: dict[str, Any] | None = None
        self._syncing_job_combo = False

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(_POLL_INTERVAL_MS)
        self._poll_timer.timeout.connect(self._on_poll_tick)

        self._build_ui()

    def _effective_db_path(self) -> Path:
        return self._queue_db_path if self._queue_db_path is not None else default_queue_db_path()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(10)

        # Top control bar: selector + refresh + job lifecycle controls.
        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        job_label = QLabel("队列任务")
        job_label.setObjectName("config_hint_label")
        top_row.addWidget(job_label)

        self._job_combo = NoWheelComboBox()
        self._job_combo.setObjectName("queue_task_job_combo")
        self._job_combo.setMinimumWidth(260)
        self._job_combo.currentIndexChanged.connect(self._on_job_combo_changed)
        top_row.addWidget(self._job_combo, 1)

        self._refresh_btn = QPushButton(QUEUE_TASK_CENTER_COPY["refresh"])
        self._refresh_btn.setObjectName("secondary_btn")
        self._refresh_btn.clicked.connect(lambda: self.refresh_jobs())
        top_row.addWidget(self._refresh_btn)

        self._new_from_projects_btn = QPushButton(QUEUE_TASK_CENTER_COPY["new_from_projects"])
        self._new_from_projects_btn.setObjectName("secondary_btn")
        self._new_from_projects_btn.clicked.connect(self._handle_new_from_projects)
        top_row.addWidget(self._new_from_projects_btn)
        if self._on_new_from_projects is None:
            self._new_from_projects_btn.hide()
        root.addLayout(top_row)

        # Non-writeback notice (permanent).
        self._no_writeback_banner = QLabel(QUEUE_TASK_CENTER_COPY["no_writeback_banner"])
        self._no_writeback_banner.setObjectName("config_hint_label")
        self._no_writeback_banner.setWordWrap(True)
        root.addWidget(self._no_writeback_banner)

        # Job-level action strip (strictly driven by overview["allowed_actions"]).
        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self._start_btn = QPushButton("启动")
        self._start_btn.setObjectName("primary_btn")
        self._start_btn.clicked.connect(lambda: self._run_job_action("start"))

        self._pause_btn = QPushButton("暂停")
        self._pause_btn.setObjectName("secondary_btn")
        self._pause_btn.clicked.connect(lambda: self._run_job_action("pause"))

        self._resume_btn = QPushButton("继续")
        self._resume_btn.setObjectName("secondary_btn")
        self._resume_btn.clicked.connect(lambda: self._run_job_action("resume"))

        self._stop_btn = QPushButton("停止")
        self._stop_btn.setObjectName("kill_btn")
        self._stop_btn.clicked.connect(lambda: self._run_job_action("stop"))

        self._retry_failed_btn = QPushButton("重试失败项")
        self._retry_failed_btn.setObjectName("secondary_btn")
        self._retry_failed_btn.clicked.connect(lambda: self._run_job_action("retry_failed"))

        self._job_action_buttons: dict[str, QPushButton] = {
            "start": self._start_btn,
            "pause": self._pause_btn,
            "resume": self._resume_btn,
            "stop": self._stop_btn,
            "retry_failed": self._retry_failed_btn,
        }
        for btn in self._job_action_buttons.values():
            btn.setEnabled(False)
            action_row.addWidget(btn)
        action_row.addStretch(1)
        root.addLayout(action_row)

        # Explicit pause-reason banner (budget/balance/pricing/unknown outcome).
        self._pause_banner = QLabel("")
        self._pause_banner.setObjectName("queue_task_pause_banner")
        self._pause_banner.setWordWrap(True)
        root.addWidget(self._pause_banner)
        self._pause_banner.hide()

        # Empty state label.
        self._empty_label = QLabel(QUEUE_TASK_CENTER_COPY["empty_state"])
        self._empty_label.setObjectName("config_hint_label")
        self._empty_label.setWordWrap(True)
        root.addWidget(self._empty_label)

        # Overview card with strictly separated metrics & cost/estimate/budget.
        self._summary_group = QGroupBox(QUEUE_TASK_CENTER_COPY["summary_group"])
        self._summary_group.setObjectName("queue_task_summary_group")
        summary_grid = QGridLayout(self._summary_group)
        summary_grid.setSpacing(6)

        self._status_value_label = QLabel("—")
        self._mode_value_label = QLabel("—")
        self._model_value_label = QLabel("—")
        self._this_round_label = QLabel("—")
        self._history_reused_label = QLabel("—")
        self._valid_results_label = QLabel("—")
        self._failed_count_label = QLabel("—")
        self._unfinished_count_label = QLabel("—")
        self._check_conclusion_label = QLabel("未检查")
        self._actual_cost_label = QLabel("未知")
        self._estimated_cost_label = QLabel("未知")
        self._budget_label = QLabel("未设置")
        self._reserved_cost_label = QLabel("$0.0000")
        self._remaining_budget_label = QLabel("未设置")
        self._category_breakdown_label = QLabel("—")
        self._category_breakdown_label.setWordWrap(True)

        pairs_row0 = (
            ("状态", self._status_value_label),
            ("模式", self._mode_value_label),
            ("模型", self._model_value_label),
        )
        for col, (title, widget) in enumerate(pairs_row0):
            summary_grid.addWidget(QLabel(f"{title}："), 0, col * 2)
            summary_grid.addWidget(widget, 0, col * 2 + 1)

        pairs_row1 = (
            ("本轮处理", self._this_round_label),
            ("历史复用", self._history_reused_label),
            ("有效译文", self._valid_results_label),
        )
        for col, (title, widget) in enumerate(pairs_row1):
            summary_grid.addWidget(QLabel(f"{title}："), 1, col * 2)
            summary_grid.addWidget(widget, 1, col * 2 + 1)

        pairs_row2 = (
            ("失败", self._failed_count_label),
            ("未完成", self._unfinished_count_label),
            ("检查结论", self._check_conclusion_label),
        )
        for col, (title, widget) in enumerate(pairs_row2):
            summary_grid.addWidget(QLabel(f"{title}："), 2, col * 2)
            summary_grid.addWidget(widget, 2, col * 2 + 1)

        pairs_row3 = (
            (QUEUE_TASK_CENTER_COPY["actual_cost_label"], self._actual_cost_label),
            (QUEUE_TASK_CENTER_COPY["estimated_cost_label"], self._estimated_cost_label),
            (QUEUE_TASK_CENTER_COPY["budget_label"], self._budget_label),
        )
        for col, (title, widget) in enumerate(pairs_row3):
            summary_grid.addWidget(QLabel(f"{title}："), 3, col * 2)
            summary_grid.addWidget(widget, 3, col * 2 + 1)

        pairs_row4 = (
            (QUEUE_TASK_CENTER_COPY["reserved_cost_label"], self._reserved_cost_label),
            (QUEUE_TASK_CENTER_COPY["remaining_budget_label"], self._remaining_budget_label),
        )
        for col, (title, widget) in enumerate(pairs_row4):
            summary_grid.addWidget(QLabel(f"{title}："), 4, col * 2)
            summary_grid.addWidget(widget, 4, col * 2 + 1)
        summary_grid.addWidget(QLabel(f"{QUEUE_TASK_CENTER_COPY['category_breakdown_label']}："), 5, 0)
        summary_grid.addWidget(self._category_breakdown_label, 5, 1, 1, 5)
        root.addWidget(self._summary_group)

        # Vertical splitter: items table on top, stage detail + log viewer below.
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setObjectName("queue_task_splitter")

        items_group = QGroupBox(QUEUE_TASK_CENTER_COPY["items_group"])
        items_layout = QVBoxLayout(items_group)
        items_layout.setSpacing(6)

        item_actions = QHBoxLayout()
        item_actions.setSpacing(8)
        self._move_up_btn = QPushButton("上移")
        self._move_up_btn.setObjectName("secondary_btn")
        self._move_up_btn.clicked.connect(lambda: self._run_item_action("move_up"))

        self._move_down_btn = QPushButton("下移")
        self._move_down_btn.setObjectName("secondary_btn")
        self._move_down_btn.clicked.connect(lambda: self._run_item_action("move_down"))

        self._skip_item_btn = QPushButton("跳过此项")
        self._skip_item_btn.setObjectName("secondary_btn")
        self._skip_item_btn.clicked.connect(lambda: self._run_item_action("skip"))

        self._retry_item_btn = QPushButton("重试此项")
        self._retry_item_btn.setObjectName("secondary_btn")
        self._retry_item_btn.clicked.connect(lambda: self._run_item_action("retry"))

        self._item_action_buttons: dict[str, QPushButton] = {
            "move_up": self._move_up_btn,
            "move_down": self._move_down_btn,
            "skip": self._skip_item_btn,
            "retry": self._retry_item_btn,
        }
        for btn in self._item_action_buttons.values():
            btn.setEnabled(False)
            item_actions.addWidget(btn)
        item_actions.addStretch(1)
        items_layout.addLayout(item_actions)

        self._items_table = QTableWidget(0, len(_ITEM_COLUMNS))
        self._items_table.setObjectName("queue_task_items_table")
        self._items_table.setHorizontalHeaderLabels(list(_ITEM_COLUMNS))
        self._items_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._items_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._items_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._items_table.setAlternatingRowColors(True)
        self._items_table.verticalHeader().setVisible(False)
        item_hdr = self._items_table.horizontalHeader()
        item_hdr.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        item_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        item_hdr.setSectionResizeMode(11, QHeaderView.ResizeMode.Stretch)
        self._items_table.itemSelectionChanged.connect(self._on_item_selection_changed)
        items_layout.addWidget(self._items_table, 1)
        splitter.addWidget(items_group)

        bottom_splitter = QSplitter(Qt.Orientation.Horizontal)
        stages_group = QGroupBox(QUEUE_TASK_CENTER_COPY["stages_group"])
        stages_layout = QVBoxLayout(stages_group)
        self._stages_table = QTableWidget(0, len(_STAGE_COLUMNS))
        self._stages_table.setObjectName("queue_task_stages_table")
        self._stages_table.setHorizontalHeaderLabels(list(_STAGE_COLUMNS))
        self._stages_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._stages_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._stages_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._stages_table.verticalHeader().setVisible(False)
        stage_hdr = self._stages_table.horizontalHeader()
        stage_hdr.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        stage_hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self._stages_table.itemSelectionChanged.connect(self._on_stage_selection_changed)
        stages_layout.addWidget(self._stages_table, 1)
        bottom_splitter.addWidget(stages_group)

        logs_group = QGroupBox(QUEUE_TASK_CENTER_COPY["logs_group"])
        logs_layout = QVBoxLayout(logs_group)
        self._log_path_label = QLabel("—")
        self._log_path_label.setObjectName("config_hint_label")
        self._log_path_label.setWordWrap(True)
        logs_layout.addWidget(self._log_path_label)
        self._log_view = QPlainTextEdit()
        self._log_view.setObjectName("queue_task_log_view")
        self._log_view.setReadOnly(True)
        self._log_view.setPlaceholderText("选择队列项目或阶段后在此显示尾部日志。")
        logs_layout.addWidget(self._log_view, 1)
        bottom_splitter.addWidget(logs_group)
        bottom_splitter.setSizes([420, 420])
        splitter.addWidget(bottom_splitter)
        splitter.setSizes([280, 220])
        root.addWidget(splitter, 1)

    # ------------------------------------------------------------------
    # Lifecycle & lazy loading
    # ------------------------------------------------------------------
    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if not self._shutdown_requested:
            self.activate_section()

    def hideEvent(self, event) -> None:
        self._poll_timer.stop()
        super().hideEvent(event)

    def activate_section(self) -> None:
        """Lazy-load queue state on first show and refresh while visible."""
        if self._shutdown_requested:
            return
        self._initialized = True
        self.refresh_jobs()
        self._sync_poll_timer()

    def request_shutdown(self) -> None:
        self._shutdown_requested = True
        self._poll_timer.stop()

    def _sync_poll_timer(self) -> None:
        if self._shutdown_requested or not self.isVisible():
            self._poll_timer.stop()
            return
        status = str((self._current_snapshot or {}).get("status") or "")
        if status and status not in _TERMINAL_JOB_STATUS_VALUES:
            if not self._poll_timer.isActive():
                self._poll_timer.start()
        else:
            self._poll_timer.stop()

    def _on_poll_tick(self) -> None:
        if not self.isVisible() or self._shutdown_requested:
            self._poll_timer.stop()
            return
        current_job_id = self.current_job_id()
        self.refresh_jobs(select_job_id=current_job_id)

    def current_job_id(self) -> str:
        data = self._job_combo.currentData()
        return str(data or "").strip()

    def select_job(self, job_id: str) -> None:
        self._initialized = True
        self.refresh_jobs(select_job_id=str(job_id or "").strip())

    def _handle_new_from_projects(self) -> None:
        if self._on_new_from_projects is not None:
            self._on_new_from_projects()

    # ------------------------------------------------------------------
    # Data loading & rendering
    # ------------------------------------------------------------------
    def _try_service(self) -> QueueService | None:
        db_path = self._effective_db_path()
        if not db_path.is_file():
            return None
        return QueueService(db_path=db_path)

    def refresh_jobs(self, select_job_id: str = "") -> None:
        service = self._try_service()
        if service is None:
            self._jobs = []
            self._current_snapshot = None
            self._current_overview = None
            self._syncing_job_combo = True
            try:
                self._job_combo.clear()
            finally:
                self._syncing_job_combo = False
            self._render_empty()
            self._sync_poll_timer()
            return

        previous_id = str(select_job_id or self.current_job_id() or "").strip()
        try:
            listing = service.status(limit=50)
            jobs = list(listing.get("jobs") or ())
        except (QueueError, OSError) as exc:
            self._empty_label.setText(f"无法读取队列状态：{exc}")
            self._empty_label.setVisible(True)
            self._sync_poll_timer()
            return

        self._jobs = jobs
        target_id = previous_id
        if not target_id or not any(str(j.get("job_id") or "") == target_id for j in jobs):
            target_id = str(jobs[0].get("job_id") or "") if jobs else ""

        self._syncing_job_combo = True
        try:
            self._job_combo.clear()
            selected_idx = -1
            for idx, job in enumerate(jobs):
                jid = str(job.get("job_id") or "")
                mode_text = mode_label(str(job.get("mode") or ""))
                status_text = job_status_label(str(job.get("status") or ""))
                count = int((job.get("counts") or {}).get("total") or 0)
                label = f"{jid} · {mode_text} · {status_text}（{count} 项）"
                self._job_combo.addItem(label, jid)
                if jid == target_id:
                    selected_idx = idx
            if selected_idx >= 0:
                self._job_combo.setCurrentIndex(selected_idx)
        finally:
            self._syncing_job_combo = False

        if not target_id:
            self._current_snapshot = None
            self._current_overview = None
            self._render_empty()
        else:
            self._load_job_snapshot(target_id, service=service)
        self._sync_poll_timer()

    def _on_job_combo_changed(self) -> None:
        if self._syncing_job_combo:
            return
        jid = self.current_job_id()
        if not jid:
            self._render_empty()
            return
        self._load_job_snapshot(jid)
        self._sync_poll_timer()

    def _load_job_snapshot(self, job_id: str, *, service: QueueService | None = None) -> None:
        svc = service or self._try_service()
        if svc is None:
            self._render_empty()
            return
        try:
            snapshot = svc.status(job_id)
        except (QueueError, OSError) as exc:
            self._empty_label.setText(f"读取任务 {job_id} 失败：{exc}")
            self._empty_label.setVisible(True)
            return
        self._current_snapshot = snapshot
        overview = snapshot.get("overview")
        if not isinstance(overview, Mapping):
            overview = summarize_job_overview(snapshot)
        self._current_overview = dict(overview)
        self._render_snapshot(snapshot, self._current_overview)

    def _render_empty(self) -> None:
        self._empty_label.setText(QUEUE_TASK_CENTER_COPY["empty_state"])
        self._empty_label.setVisible(True)
        for btn in self._job_action_buttons.values():
            btn.setEnabled(False)
        for btn in self._item_action_buttons.values():
            btn.setEnabled(False)
        self._status_value_label.setText("—")
        self._mode_value_label.setText("—")
        self._model_value_label.setText("—")
        self._this_round_label.setText("—")
        self._history_reused_label.setText("—")
        self._valid_results_label.setText("—")
        self._failed_count_label.setText("—")
        self._unfinished_count_label.setText("—")
        self._check_conclusion_label.setText("未检查")
        self._actual_cost_label.setText("未知")
        self._estimated_cost_label.setText("未知")
        self._budget_label.setText("未设置")
        self._reserved_cost_label.setText("$0.0000")
        self._remaining_budget_label.setText("未设置")
        self._category_breakdown_label.setText("—")
        self._pause_banner.clear()
        self._pause_banner.hide()
        self._items_table.setRowCount(0)
        self._stages_table.setRowCount(0)
        self._log_path_label.setText("—")
        self._log_view.clear()

    def _render_snapshot(self, snapshot: Mapping[str, Any], overview: Mapping[str, Any]) -> None:
        self._empty_label.setVisible(False)
        allowed = overview.get("allowed_actions") if isinstance(overview.get("allowed_actions"), Mapping) else {}
        for action_key, btn in self._job_action_buttons.items():
            btn.setEnabled(bool(allowed.get(action_key)))

        totals = overview.get("totals") if isinstance(overview.get("totals"), Mapping) else {}
        check_summary = overview.get("check_summary") if isinstance(overview.get("check_summary"), Mapping) else {}
        self._status_value_label.setText(str(overview.get("status_label") or "—"))
        self._mode_value_label.setText(str(overview.get("mode_label") or "—"))
        self._model_value_label.setText(str(overview.get("model_override") or "默认配置"))
        self._this_round_label.setText(format_count_value(totals.get("this_round_processed")))
        self._history_reused_label.setText(format_count_value(totals.get("history_reused")))
        self._valid_results_label.setText(format_count_value(totals.get("valid_results")))
        self._failed_count_label.setText(format_count_value(totals.get("failed_count")))
        self._unfinished_count_label.setText(format_count_value(totals.get("unfinished_count")))
        self._check_conclusion_label.setText(str(check_summary.get("label") or "未检查"))
        self._actual_cost_label.setText(str(totals.get("actual_cost_display") or "未知"))
        self._estimated_cost_label.setText(str(totals.get("estimated_cost_display") or "未知"))
        self._budget_label.setText(str(overview.get("budget_display") or "未设置"))
        budget_summary = overview.get("budget_summary") if isinstance(overview.get("budget_summary"), Mapping) else {}
        self._reserved_cost_label.setText(
            str(budget_summary.get("reserved_cost_display") or totals.get("reserved_cost_display") or "$0.0000")
        )
        self._remaining_budget_label.setText(
            str(budget_summary.get("remaining_budget_display") or totals.get("remaining_budget_display") or "未设置")
        )
        by_cat = budget_summary.get("by_category") if isinstance(budget_summary.get("by_category"), Mapping) else {}
        cat_parts: list[str] = []
        for cat_key in ("translation", "keywords", "project_analysis", "embedding"):
            cat_info = by_cat.get(cat_key) if isinstance(by_cat.get(cat_key), Mapping) else {}
            if not cat_info:
                continue
            label = str(cat_info.get("label") or cat_key)
            act = str(cat_info.get("actual_display") or "未知")
            est = str(cat_info.get("estimated_display") or "未知")
            resv = str(cat_info.get("reserved_display") or "$0.0000")
            cat_parts.append(f"{label}（实付 {act} / 预估 {est} / 预留 {resv}）")
        self._category_breakdown_label.setText("；".join(cat_parts) if cat_parts else "—")

        pause_code = str(overview.get("pause_code") or "").strip()
        pause_label = str(overview.get("pause_label") or "").strip()
        pause_reason = str(overview.get("pause_reason") or "").strip()
        if pause_code or pause_reason:
            parts = [p for p in (pause_label or pause_code, pause_reason) if p]
            self._pause_banner.setText("暂停原因：" + " — ".join(parts))
            self._pause_banner.show()
        else:
            self._pause_banner.clear()
            self._pause_banner.hide()

        selected_item_id = self._selected_item_id()
        item_summaries = list(overview.get("items") or ())
        self._items_table.blockSignals(True)
        try:
            self._items_table.setRowCount(len(item_summaries))
            restore_row = 0 if item_summaries else -1
            for row_idx, item_sum in enumerate(item_summaries):
                cc = item_sum.get("check_conclusion") or {}
                values = (
                    str(int(item_sum.get("position") or row_idx) + 1),
                    str(item_sum.get("project_name") or item_sum.get("project_key") or ""),
                    str(item_sum.get("status_label") or ""),
                    str(item_sum.get("current_stage_label") or ""),
                    str(item_sum.get("readiness") or "—"),
                    str(item_sum.get("active_run_id") or "—"),
                    format_count_value(item_sum.get("this_round_processed")),
                    format_count_value(item_sum.get("history_reused")),
                    format_count_value(item_sum.get("valid_results")),
                    format_count_value(item_sum.get("failed_count")),
                    format_count_value(item_sum.get("unfinished_count")),
                    str(cc.get("label") or "未检查"),
                )
                for col_idx, text in enumerate(values):
                    cell = QTableWidgetItem(text)
                    cell.setData(Qt.ItemDataRole.UserRole, str(item_sum.get("item_id") or ""))
                    if item_sum.get("error_message"):
                        cell.setToolTip(str(item_sum.get("error_message")))
                    self._items_table.setItem(row_idx, col_idx, cell)
                if selected_item_id and str(item_sum.get("item_id") or "") == selected_item_id:
                    restore_row = row_idx
            if restore_row >= 0:
                self._items_table.selectRow(restore_row)
        finally:
            self._items_table.blockSignals(False)
        self._on_item_selection_changed()

    def _selected_item_id(self) -> str:
        sel = self._items_table.selectionModel()
        if sel is None:
            return ""
        rows = sel.selectedRows()
        if not rows:
            return ""
        item = self._items_table.item(rows[0].row(), 0)
        return str(item.data(Qt.ItemDataRole.UserRole) or "") if item is not None else ""

    def _selected_raw_item(self) -> Mapping[str, Any] | None:
        item_id = self._selected_item_id()
        if not item_id or not self._current_snapshot:
            return None
        for it in self._current_snapshot.get("items") or ():
            if isinstance(it, Mapping) and str(it.get("item_id") or "") == item_id:
                return it
        return None

    def _selected_item_summary(self) -> Mapping[str, Any] | None:
        item_id = self._selected_item_id()
        if not item_id or not self._current_overview:
            return None
        for it in self._current_overview.get("items") or ():
            if isinstance(it, Mapping) and str(it.get("item_id") or "") == item_id:
                return it
        return None

    def _on_item_selection_changed(self) -> None:
        summary = self._selected_item_summary()
        raw_item = self._selected_raw_item()
        allowed = summary.get("allowed_actions") if isinstance(summary, Mapping) and isinstance(summary.get("allowed_actions"), Mapping) else {}
        for key, btn in self._item_action_buttons.items():
            btn.setEnabled(bool(allowed.get(key)))

        stages = list((raw_item or {}).get("stages") or ())
        self._stages_table.blockSignals(True)
        try:
            self._stages_table.setRowCount(len(stages))
            for idx, st in enumerate(stages):
                note = str(st.get("error_message") or "")
                if not note and isinstance(st.get("result"), Mapping):
                    res = st["result"]
                    note = str(res.get("readiness_reason") or res.get("action") or res.get("status") or "")
                values = (
                    stage_name_label(str(st.get("stage_name") or "")),
                    stage_status_label(str(st.get("status") or "")),
                    str(int(st.get("attempt_count") or 0)),
                    str(st.get("run_id") or "—"),
                    str(st.get("error_code") or "—"),
                    note or "—",
                )
                for col_idx, text in enumerate(values):
                    cell = QTableWidgetItem(text)
                    cell.setData(Qt.ItemDataRole.UserRole, str(st.get("stage_name") or ""))
                    self._stages_table.setItem(idx, col_idx, cell)
            if stages:
                self._stages_table.selectRow(0)
        finally:
            self._stages_table.blockSignals(False)
        self._on_stage_selection_changed()

    def _on_stage_selection_changed(self) -> None:
        raw_item = self._selected_raw_item()
        log_path: Path | None = None
        if raw_item is not None:
            sel = self._stages_table.selectionModel()
            stage_name = ""
            if sel is not None and sel.selectedRows():
                cell = self._stages_table.item(sel.selectedRows()[0].row(), 0)
                if cell is not None:
                    stage_name = str(cell.data(Qt.ItemDataRole.UserRole) or "")
            for st in raw_item.get("stages") or ():
                if stage_name and str(st.get("stage_name") or "") != stage_name:
                    continue
                attempts = list(st.get("attempts") or ())
                for att in reversed(attempts):
                    lp = str(att.get("log_path") or "").strip()
                    if lp:
                        candidate = Path(lp)
                        if candidate.is_file():
                            log_path = candidate
                            break
                if log_path is not None:
                    break
        if log_path is None:
            worker_log = self._effective_db_path().parent / "worker.log"
            if worker_log.is_file():
                log_path = worker_log
        if log_path is not None:
            self._log_path_label.setText(str(log_path))
            self._log_view.setPlainText(_read_bounded_tail(log_path))
        else:
            self._log_path_label.setText("暂无日志文件")
            self._log_view.clear()

    # ------------------------------------------------------------------
    # Actions (strictly reusing QueueService)
    # ------------------------------------------------------------------
    def _confirm_unknown_billing_retry(self, items: list[Mapping[str, Any]]) -> bool | None:
        evidence_lines: list[str] = []
        for it in items:
            ev_list = it.get("unacknowledged_outcome_unknown") or ()
            if not ev_list:
                continue
            name = str(it.get("project_name") or it.get("project_key") or it.get("item_id") or "")
            for ev in ev_list:
                if not isinstance(ev, Mapping):
                    continue
                rid = str(ev.get("run_id") or "—")
                code = str(ev.get("error_code") or "OUTCOME_UNKNOWN")
                log_p = str(ev.get("log_path") or "—")
                evidence_lines.append(f"- {name} | code={code} | run_id={rid} | log={log_p}")
        if not evidence_lines:
            return False
        detail = "\n".join(evidence_lines[:10])
        body = f"{QUEUE_TASK_CENTER_COPY['unknown_retry_body']}\n\n{detail}"
        if message_box_question(self, QUEUE_TASK_CENTER_COPY["unknown_retry_title"], body):
            return True
        return None

    def _run_job_action(self, action: str) -> None:
        job_id = self.current_job_id()
        if not job_id:
            return
        service = self._try_service()
        if service is None:
            return
        try:
            if action == "start":
                service.start_job(job_id)
            elif action == "pause":
                service.pause_job(job_id)
            elif action == "resume":
                service.resume_job(job_id, start=True)
            elif action == "stop":
                service.stop_job(job_id)
            elif action == "retry_failed":
                items = [
                    it
                    for it in (self._current_overview or {}).get("items") or ()
                    if isinstance(it, Mapping) and str(it.get("status") or "") in {"failed", "blocked"}
                ]
                ack = self._confirm_unknown_billing_retry(items)
                if ack is None:
                    return
                service.retry_item(job_id, ack_unknown_billing=ack)
            else:
                return
        except (QueueError, OSError, ValueError) as exc:
            message_box_warning(self, QUEUE_TASK_CENTER_COPY["title"], str(exc))
            return
        self.refresh_jobs(select_job_id=job_id)

    def _run_item_action(self, action: str) -> None:
        job_id = self.current_job_id()
        item_id = self._selected_item_id()
        if not job_id or not item_id or not self._current_snapshot:
            return
        service = self._try_service()
        if service is None:
            return
        try:
            if action in {"move_up", "move_down"}:
                pending_ids = [
                    str(it.get("item_id") or "")
                    for it in self._current_snapshot.get("items") or ()
                    if isinstance(it, Mapping) and str(it.get("status") or "") == "pending"
                ]
                if item_id not in pending_ids:
                    return
                idx = pending_ids.index(item_id)
                swap_idx = idx - 1 if action == "move_up" else idx + 1
                if not (0 <= swap_idx < len(pending_ids)):
                    return
                pending_ids[idx], pending_ids[swap_idx] = pending_ids[swap_idx], pending_ids[idx]
                service.reorder_job(job_id, pending_ids)
            elif action == "skip":
                service.skip_item(job_id, item_id)
            elif action == "retry":
                summary = self._selected_item_summary()
                ack = self._confirm_unknown_billing_retry([summary] if isinstance(summary, Mapping) else [])
                if ack is None:
                    return
                service.retry_item(job_id, item_id, ack_unknown_billing=ack)
            else:
                return
        except (QueueError, OSError, ValueError) as exc:
            message_box_warning(self, QUEUE_TASK_CENTER_COPY["title"], str(exc))
            return
        self.refresh_jobs(select_job_id=job_id)
