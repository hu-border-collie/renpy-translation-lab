"""Sanitized progress event sequences and snapshot fixtures for P0 contract tests."""
from __future__ import annotations

from gui_qt.reports.progress_display import (
    ProgressCounter,
    ProgressIdentity,
    ProgressMetric,
    ProgressStage,
    UnifiedProgressSnapshot,
)

RESUMED_KEYWORD_STDERR_SEQUENCE: tuple[str, ...] = (
    "Sync keyword queue: total=768; reused=655; pending=113; failed=112; incomplete=1.",
    "Sync keyword saved: 768/768 requests; resumed=768.",
    "[1/113] fixture-block-01",
    "Sync keyword phase: waiting fixture-block-01",
    "  targeted retry: 40 items",
    "Sync keyword saved: 768/768 requests; resumed=768.",
    "Sync keyword progress: 1/113 pending blocks processed.",
    # Duplicate and mismatched-denominator lines that must be ignored cleanly.
    "Sync keyword progress: 1/113 pending blocks processed.",
    "Sync keyword progress: 1/768 pending blocks processed.",
)

FULLY_RESTORED_KEYWORD_STDERR_SEQUENCE: tuple[str, ...] = (
    "Sync keyword queue: total=768; reused=768; pending=0; failed=0; incomplete=0.",
    "Sync keyword saved: 768/768 requests; resumed=768.",
)

UNKNOWN_TO_DETERMINATE_SCAN_SNAPSHOTS: tuple[UnifiedProgressSnapshot, ...] = (
    UnifiedProgressSnapshot(
        identity=ProgressIdentity(
            project_key="C:/FixtureGame/work",
            task_kind="project_scan",
            run_id="scan-1",
            attempt_id="attempt-1",
            stage_key="scan",
        ),
        status="preparing",
        stage=ProgressStage(label="扫描原文", index=1, total=2),
        primary=ProgressCounter(label="文件", current=12, total=None, unit="个文件"),
        indeterminate=True,
        current_item="game/tl/schinese/script.rpy",
        eta_seconds=25,
    ),
    UnifiedProgressSnapshot(
        identity=ProgressIdentity(
            project_key="C:/FixtureGame/work",
            task_kind="project_scan",
            run_id="scan-1",
            attempt_id="attempt-1",
            stage_key="scan",
        ),
        status="running",
        stage=ProgressStage(label="检查原文", index=2, total=2),
        primary=ProgressCounter(label="文件", current=6, total=20, unit="个文件"),
        indeterminate=False,
        metrics=(
            ProgressMetric(category="total", label="项目总量", value=20, unit="个文件"),
        ),
        current_item="game/tl/schinese/screens.rpy",
        eta_seconds=14,
    ),
)

REMOTE_WAITING_SNAPSHOT = UnifiedProgressSnapshot(
    identity=ProgressIdentity(
        project_key="C:/FixtureGame/work",
        task_kind="batch_translation",
        run_id="batch-run-1",
        attempt_id="attempt-1",
        stage_key="remote",
    ),
    status="waiting",
    stage=ProgressStage(label="云端排队与处理", index=2, total=4),
    primary=ProgressCounter(label="请求块", current=40, total=100, unit="个请求块"),
    metrics=(
        ProgressMetric(category="saved", label="已保存记录", value=40, total=100, unit="个"),
    ),
    waiting_detail="正在等待远端批量任务完成",
    next_action_hint="稍后刷新云端状态",
    eta_seconds=120,
)

PARTIAL_COMPLETION_WITH_UNKNOWN_SNAPSHOT = UnifiedProgressSnapshot(
    identity=ProgressIdentity(
        project_key="C:/FixtureGame/work",
        task_kind="sync_translation",
        run_id="sync-run-1",
        attempt_id="attempt-1",
        stage_key="execute",
    ),
    status="partial",
    stage=ProgressStage(label="本轮执行结束", index=3, total=4),
    primary=ProgressCounter(label="本轮已处理", current=100, total=100, unit="条"),
    metrics=(
        ProgressMetric(category="valid", label="有效成果", value=92, unit="条"),
        ProgressMetric(category="failed", label="失败项", value=5, unit="条"),
        ProgressMetric(category="unknown", label="结果未知", value=3, unit="条"),
        ProgressMetric(category="coverage", label="项目总体覆盖", value=None, unit="%"),
    ),
    next_action_hint="核对失败项或使用「复用结果新建任务」",
    eta_seconds=10,
)

STALE_LATE_EVENT_SNAPSHOT = UnifiedProgressSnapshot(
    identity=ProgressIdentity(
        project_key="C:/OtherGame/work",
        task_kind="sync_translation",
        run_id="sync-run-old",
        attempt_id="attempt-0",
        stage_key="prepare",
    ),
    status="running",
    primary=ProgressCounter(label="旧任务", current=99, total=100, unit="条"),
)

# -- P1 fixtures (sync_keywords, sync_translation, bootstrap) ----------------

SYNC_KEYWORD_PARTIAL_MANIFEST: dict[str, object] = {
    "job_state": "SYNC_PARTIAL",
    "summary": {"chunk_count": 768},
    "sync_summary": {
        "request_count": 768,
        "restored_request_count": 655,
        "pending_request_count": 113,
        "processed_pending_request_count": 113,
        "checkpointed_request_count": 768,
        "successful_request_count": 740,
        "failed_request_count": 28,
        "contract_partial_requests": 4,
        "contract_final_complete_chunks": 736,
    },
}

SYNC_KEYWORD_INTERRUPTED_MANIFEST: dict[str, object] = {
    "job_state": "SYNC_RUNNING",
    "summary": {"chunk_count": 768},
    "sync_summary": {
        "request_count": 768,
        "restored_request_count": 655,
        "pending_request_count": 113,
        "processed_pending_request_count": 20,
        "checkpointed_request_count": 675,
        "successful_request_count": 675,
        "failed_request_count": 0,
        "contract_partial_requests": 0,
        "contract_final_complete_chunks": 675,
    },
}

SYNC_KEYWORD_COMPLETED_MANIFEST: dict[str, object] = {
    "job_state": "SYNC_COMPLETED",
    "summary": {"chunk_count": 768},
    "sync_summary": {
        "request_count": 768,
        "restored_request_count": 655,
        "pending_request_count": 113,
        "processed_pending_request_count": 113,
        "checkpointed_request_count": 768,
        "successful_request_count": 768,
        "failed_request_count": 0,
        "contract_partial_requests": 0,
        "contract_final_complete_chunks": 768,
    },
}

DURABLE_SYNC_PREPARING_SNAPSHOT: dict[str, object] = {
    "run_id": "run-fixture-01",
    "run_status": "preparing",
    "next_action": "",
    "progress": {
        "items": {},
        "requests": {},
    },
}

DURABLE_SYNC_RUNNING_SNAPSHOT: dict[str, object] = {
    "run_id": "run-fixture-01",
    "run_status": "running",
    "next_action": "",
    "progress": {
        "items": {"expected": 100, "accepted": 40, "unresolved": 60},
        "requests": {"total": 10, "succeeded": 4, "pending": 5, "in_flight": 1},
    },
}

DURABLE_SYNC_WAITING_SNAPSHOT: dict[str, object] = {
    "run_id": "run-fixture-01",
    "run_status": "waiting",
    "next_action": "",
    "progress": {
        "items": {"expected": 100, "accepted": 40, "unresolved": 60},
        "requests": {"total": 10, "succeeded": 4, "pending": 5, "in_flight": 1},
    },
}

DURABLE_SYNC_CANCEL_REQUESTED_SNAPSHOT: dict[str, object] = {
    "run_id": "run-fixture-01",
    "run_status": "running",
    "cancellation": {"requested": True},
    "next_action": "",
    "progress": {
        "items": {"expected": 100, "accepted": 50, "unresolved": 50},
        "requests": {"total": 10, "succeeded": 5, "pending": 4, "in_flight": 1},
    },
}

DURABLE_SYNC_PARTIAL_SNAPSHOT: dict[str, object] = {
    "run_id": "run-fixture-01",
    "run_status": "completed_with_errors",
    "next_action": "check_or_derive",
    "progress": {
        "items": {"expected": 100, "accepted": 88, "unresolved": 12},
        "requests": {
            "total": 10,
            "succeeded": 8,
            "retryable_failed": 1,
            "terminal_failed": 1,
            "outcome_unknown": 2,
        },
    },
}

DURABLE_SYNC_CANCELLED_SNAPSHOT: dict[str, object] = {
    "run_id": "run-fixture-01",
    "run_status": "cancelled",
    "next_action": "resume",
    "progress": {
        "items": {"expected": 100, "accepted": 60, "unresolved": 40},
        "requests": {"total": 10, "succeeded": 6, "pending": 4, "in_flight": 0},
    },
}

DURABLE_SYNC_COMPLETED_SNAPSHOT: dict[str, object] = {
    "run_id": "run-fixture-01",
    "run_status": "completed",
    "next_action": "check",
    "progress": {
        "items": {"expected": 100, "accepted": 100, "unresolved": 0},
        "requests": {"total": 10, "succeeded": 10, "pending": 0, "in_flight": 0},
    },
}

DURABLE_SYNC_FAILED_SNAPSHOT: dict[str, object] = {
    "run_id": "run-fixture-01",
    "run_status": "failed",
    "next_action": "derive",
    "progress": {
        "items": {"expected": 100, "accepted": 10, "unresolved": 90},
        "requests": {"total": 10, "succeeded": 1, "terminal_failed": 3},
    },
}

MV_BOOTSTRAP_STDERR_SEQUENCE: tuple[str, ...] = (
    "MV context preparation: 20 segments, 4 reused, 16 pending.",
    "MV context embedding request: 1-16/16",
    "MV context checkpoint progress: 16/16 saved, 0 resumed.",
    "MV context embedding progress: 16/16",
    "MV context preparation complete: 20 segments.",
)

RENPY_SOURCE_INDEX_STDERR_SEQUENCE: tuple[str, ...] = (
    "- Total segments scanned from files: 40",
    "- New/updated segments (need embeddings): 30",
    "- Unchanged segments (reusing embeddings): 10",
    "Reused embeddings written: 10",
    "Generating embeddings for 30 segments",
    "Source index embedding progress: 40/40 scanned, 15 embedded, 25 stored",
    "Sync complete.",
)

# -- P2 fixtures (SDK setup, registry scan, installs, project analysis) -----

PROJECT_ANALYSIS_STDERR_SEQUENCE: tuple[str, ...] = (
    'PROJECT_ANALYSIS_PROGRESS {"stage":"label","completed":0,"total":0}',
    'PROJECT_ANALYSIS_PROGRESS {"stage":"label","completed":2,"total":4,"resumed_responses":1}',
    'PROJECT_ANALYSIS_PROGRESS {"stage":"complete","completed":4,"total":4}',
)

SDK_INSTALL_PROGRESS_EVENTS: tuple[tuple[str, int, int], ...] = (
    ("preparing", 0, 0),
    ("download", 50, 100),
    ("download", 100, 100),
    ("extract", 3, 10),
)

REGISTRY_TASK_PROGRESS_EVENTS: tuple[tuple[int, int, str], ...] = (
    (0, 0, ""),
    (2, 5, "Game_Beta"),
)
