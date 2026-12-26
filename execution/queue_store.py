"""SQLite WAL transactional persistence store for the #718 queue (P2).

Owns queue jobs, ordered project items, per-stage status, attempt history
(including spawned child PID and creation timestamp), worker leases, and audit
events. Contains no subprocess launcher, provider call, or Qt dependency.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Callable, Mapping, Sequence

from execution.project_run_config import (
    ProjectRunConfigError,
    assert_no_inline_secrets,
)
from execution.queue_contracts import (
    DEFAULT_WORKER_LEASE_KEY,
    INFLIGHT_ATTEMPT_STATUSES,
    QUEUE_SCHEMA_VERSION,
    RESETTABLE_STAGE_STATUSES,
    RETRYABLE_ITEM_STATUSES,
    RUNNABLE_ITEM_STATUSES,
    TERMINAL_JOB_STATUSES,
    TERMINAL_STAGE_OK_STATUSES,
    AttemptStatus,
    ItemStatus,
    JobStatus,
    QueueError,
    QueueErrorCode,
    QueueMode,
    StageStatus,
    build_attempt_id,
    build_item_id,
    build_job_id,
    canonical_json,
    normalize_mode,
    stages_for_mode,
    utcnow_iso,
    validate_stages,
)

DEFAULT_BUSY_TIMEOUT_MS = 5000
DEFAULT_LEASE_TTL_SECONDS = 60.0


def default_queue_db_path(tool_root: Path | str | None = None) -> Path:
    """Return the default persistent queue SQLite database path."""
    root = Path(tool_root) if tool_root is not None else Path(__file__).resolve().parents[1]
    return root / "logs" / "queue" / "queue.sqlite3"


def _lease_expiry(now_iso: str, ttl_seconds: float) -> str:
    try:
        dt = datetime.fromisoformat(now_iso.replace("Z", "+00:00"))
    except ValueError:
        dt = datetime.now(timezone.utc)
    return (dt + timedelta(seconds=float(ttl_seconds))).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _parse_iso(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _row_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def _json_load_obj(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def _json_load_list(raw: str | None) -> list[Any]:
    if not raw:
        return []
    try:
        value = json.loads(raw)
        return value if isinstance(value, list) else []
    except (TypeError, json.JSONDecodeError):
        return []


class QueueStore:
    """Transactional SQLite store for multi-project Ren'Py queue jobs."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # Initialize schema eagerly so readers and concurrent workers share a ready DB.
        with self._tx():
            pass

    def _connect(self) -> sqlite3.Connection:
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        except sqlite3.Error as exc:
            raise QueueError(
                QueueErrorCode.QUEUE_STORAGE_ERROR,
                f"Failed to open queue database '{self.db_path}': {exc}",
                details={"db_path": str(self.db_path)},
            ) from exc
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute(f"PRAGMA busy_timeout={DEFAULT_BUSY_TIMEOUT_MS}")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            self._ensure_schema(conn)
            return conn
        except Exception:
            conn.close()
            raise

    @contextmanager
    def _conn(self):
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _tx(self):
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    @staticmethod
    def _ensure_schema(conn: sqlite3.Connection) -> None:
        exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_meta'"
        ).fetchone()
        if exists is None:
            QueueStore._create_schema(conn)
            return
        row = conn.execute(
            "SELECT version FROM schema_meta ORDER BY version DESC LIMIT 1"
        ).fetchone()
        version = int(row["version"]) if row is not None else 0
        if version > QUEUE_SCHEMA_VERSION:
            raise QueueError(
                QueueErrorCode.QUEUE_SCHEMA_UNSUPPORTED,
                f"Queue schema version {version} is newer than supported {QUEUE_SCHEMA_VERSION}.",
                details={
                    "stored_version": version,
                    "supported_version": QUEUE_SCHEMA_VERSION,
                },
            )
        if version == 1:
            QueueStore._create_cost_ledger_schema(conn)
            conn.execute(
                "INSERT INTO schema_meta(version, created_by, created_at) VALUES (?, ?, ?)",
                (QUEUE_SCHEMA_VERSION, "queue_store.py:migrate_v1_to_v2", utcnow_iso()),
            )
            return
        if version != QUEUE_SCHEMA_VERSION:
            raise QueueError(
                QueueErrorCode.QUEUE_STORAGE_ERROR,
                f"Unsupported queue schema migration from version {version}.",
                details={
                    "stored_version": version,
                    "supported_version": QUEUE_SCHEMA_VERSION,
                },
            )

    @staticmethod
    def _create_cost_ledger_schema(conn: sqlite3.Connection) -> None:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS queue_cost_ledger ("
            " ledger_key TEXT PRIMARY KEY,"
            " job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,"
            " item_id TEXT NOT NULL REFERENCES job_items(item_id) ON DELETE CASCADE,"
            " stage_name TEXT NOT NULL,"
            " attempt_id TEXT NOT NULL,"
            " category TEXT NOT NULL,"
            " status TEXT NOT NULL,"
            " currency TEXT NOT NULL DEFAULT 'USD',"
            " estimated_min_usd REAL,"
            " estimated_max_usd REAL,"
            " reserved_usd REAL NOT NULL DEFAULT 0.0,"
            " actual_usd REAL,"
            " input_tokens INTEGER,"
            " output_tokens INTEGER,"
            " total_tokens INTEGER,"
            " pricing_status TEXT NOT NULL DEFAULT 'unknown',"
            " evidence_json TEXT NOT NULL DEFAULT '{}',"
            " acknowledged_at TEXT,"
            " created_at TEXT NOT NULL,"
            " updated_at TEXT NOT NULL"
            ")"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_queue_cost_ledger_job ON queue_cost_ledger(job_id, item_id, attempt_id)"
        )

    @staticmethod
    def _create_schema(conn: sqlite3.Connection) -> None:
        conn.execute(
            "CREATE TABLE schema_meta ("
            " version INTEGER PRIMARY KEY,"
            " created_by TEXT NOT NULL,"
            " created_at TEXT NOT NULL"
            ")"
        )
        conn.execute(
            "INSERT INTO schema_meta(version, created_by, created_at) VALUES (?, ?, ?)",
            (QUEUE_SCHEMA_VERSION, "queue_store.py", utcnow_iso()),
        )
        conn.execute(
            "CREATE TABLE jobs ("
            " job_id TEXT PRIMARY KEY,"
            " mode TEXT NOT NULL,"
            " status TEXT NOT NULL,"
            " options_json TEXT NOT NULL DEFAULT '{}',"
            " created_at TEXT NOT NULL,"
            " updated_at TEXT NOT NULL,"
            " started_at TEXT,"
            " finished_at TEXT,"
            " pause_reason TEXT NOT NULL DEFAULT '',"
            " stop_reason TEXT NOT NULL DEFAULT '',"
            " error_code TEXT NOT NULL DEFAULT '',"
            " error_message TEXT NOT NULL DEFAULT ''"
            ")"
        )
        conn.execute(
            "CREATE TABLE job_items ("
            " item_id TEXT PRIMARY KEY,"
            " job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,"
            " position INTEGER NOT NULL,"
            " project_id TEXT NOT NULL DEFAULT '',"
            " project_key TEXT NOT NULL,"
            " project_name TEXT NOT NULL DEFAULT '',"
            " project_root TEXT NOT NULL,"
            " run_config_path TEXT NOT NULL DEFAULT '',"
            " bound_run_id TEXT NOT NULL DEFAULT '',"
            " active_run_id TEXT NOT NULL DEFAULT '',"
            " status TEXT NOT NULL,"
            " current_stage TEXT NOT NULL DEFAULT '',"
            " skip_reason TEXT NOT NULL DEFAULT '',"
            " error_code TEXT NOT NULL DEFAULT '',"
            " error_message TEXT NOT NULL DEFAULT '',"
            " created_at TEXT NOT NULL,"
            " updated_at TEXT NOT NULL,"
            " UNIQUE(job_id, project_key)"
            ")"
        )
        conn.execute(
            "CREATE INDEX idx_job_items_job_pos ON job_items(job_id, position)"
        )
        conn.execute(
            "CREATE TABLE item_stages ("
            " item_id TEXT NOT NULL REFERENCES job_items(item_id) ON DELETE CASCADE,"
            " job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,"
            " stage_name TEXT NOT NULL,"
            " stage_order INTEGER NOT NULL,"
            " status TEXT NOT NULL,"
            " attempt_count INTEGER NOT NULL DEFAULT 0,"
            " run_id TEXT NOT NULL DEFAULT '',"
            " error_code TEXT NOT NULL DEFAULT '',"
            " error_message TEXT NOT NULL DEFAULT '',"
            " result_json TEXT NOT NULL DEFAULT '{}',"
            " updated_at TEXT NOT NULL,"
            " PRIMARY KEY (item_id, stage_name)"
            ")"
        )
        conn.execute(
            "CREATE INDEX idx_item_stages_job_item ON item_stages(job_id, item_id, stage_order)"
        )
        conn.execute(
            "CREATE TABLE stage_attempts ("
            " attempt_id TEXT PRIMARY KEY,"
            " job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,"
            " item_id TEXT NOT NULL REFERENCES job_items(item_id) ON DELETE CASCADE,"
            " stage_name TEXT NOT NULL,"
            " ordinal INTEGER NOT NULL,"
            " status TEXT NOT NULL,"
            " worker_id TEXT NOT NULL DEFAULT '',"
            " child_pid INTEGER,"
            " child_started_at TEXT,"
            " child_create_time REAL,"
            " child_command_json TEXT NOT NULL DEFAULT '[]',"
            " run_id TEXT NOT NULL DEFAULT '',"
            " exit_code INTEGER,"
            " log_path TEXT NOT NULL DEFAULT '',"
            " error_code TEXT NOT NULL DEFAULT '',"
            " error_message TEXT NOT NULL DEFAULT '',"
            " result_json TEXT NOT NULL DEFAULT '{}',"
            " created_at TEXT NOT NULL,"
            " finished_at TEXT,"
            " UNIQUE(item_id, stage_name, ordinal),"
            " FOREIGN KEY (item_id, stage_name) REFERENCES item_stages(item_id, stage_name) ON DELETE CASCADE"
            ")"
        )
        conn.execute(
            "CREATE INDEX idx_stage_attempts_job_status ON stage_attempts(job_id, status)"
        )
        conn.execute(
            "CREATE TABLE worker_leases ("
            " lease_key TEXT PRIMARY KEY,"
            " worker_id TEXT NOT NULL,"
            " worker_pid INTEGER NOT NULL,"
            " worker_create_time REAL,"
            " job_id TEXT NOT NULL DEFAULT '',"
            " acquired_at TEXT NOT NULL,"
            " heartbeat_at TEXT NOT NULL,"
            " lease_expires_at TEXT NOT NULL"
            ")"
        )
        conn.execute(
            "CREATE TABLE queue_events ("
            " event_seq INTEGER PRIMARY KEY AUTOINCREMENT,"
            " job_id TEXT NOT NULL DEFAULT '',"
            " item_id TEXT NOT NULL DEFAULT '',"
            " stage_name TEXT NOT NULL DEFAULT '',"
            " event_type TEXT NOT NULL,"
            " payload_json TEXT NOT NULL DEFAULT '{}',"
            " created_at TEXT NOT NULL"
            ")"
        )
        conn.execute(
            "CREATE INDEX idx_queue_events_job ON queue_events(job_id, event_seq)"
        )
        QueueStore._create_cost_ledger_schema(conn)

    @staticmethod
    def _record_event(
        conn: sqlite3.Connection,
        *,
        job_id: str = "",
        item_id: str = "",
        stage_name: str = "",
        event_type: str,
        payload: Mapping[str, Any] | None = None,
        now: str | None = None,
    ) -> None:
        conn.execute(
            "INSERT INTO queue_events(job_id, item_id, stage_name, event_type, payload_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                job_id,
                item_id,
                stage_name,
                event_type,
                canonical_json(dict(payload or {})),
                now or utcnow_iso(),
            ),
        )

    @staticmethod
    def _require_job_row(conn: sqlite3.Connection, job_id: str) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise QueueError(
                QueueErrorCode.QUEUE_JOB_NOT_FOUND,
                f"Queue job not found: {job_id}",
                details={"job_id": job_id},
            )
        return row

    @staticmethod
    def _require_item_row(conn: sqlite3.Connection, job_id: str, item_id: str) -> sqlite3.Row:
        row = conn.execute(
            "SELECT * FROM job_items WHERE job_id = ? AND item_id = ?",
            (job_id, item_id),
        ).fetchone()
        if row is None:
            raise QueueError(
                QueueErrorCode.QUEUE_ITEM_NOT_FOUND,
                f"Queue item '{item_id}' not found in job '{job_id}'.",
                details={"job_id": job_id, "item_id": item_id},
            )
        return row

    @staticmethod
    def _inflight_count(conn: sqlite3.Connection, job_id: str) -> int:
        placeholders = ",".join("?" for _ in INFLIGHT_ATTEMPT_STATUSES)
        values = [job_id, *(s.value for s in INFLIGHT_ATTEMPT_STATUSES)]
        row = conn.execute(
            f"SELECT COUNT(*) AS cnt FROM stage_attempts WHERE job_id = ? AND status IN ({placeholders})",
            values,
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    @staticmethod
    def _mark_remaining_pending_stopped(
        conn: sqlite3.Connection,
        job_id: str,
        now: str,
    ) -> None:
        conn.execute(
            "UPDATE item_stages SET status = ?, updated_at = ? "
            "WHERE job_id = ? AND status = ?",
            (StageStatus.STOPPED.value, now, job_id, StageStatus.PENDING.value),
        )
        conn.execute(
            "UPDATE job_items SET status = ?, updated_at = ? "
            "WHERE job_id = ? AND status = ?",
            (ItemStatus.STOPPED.value, now, job_id, ItemStatus.PENDING.value),
        )

    @staticmethod
    def _finalize_job_if_idle(
        conn: sqlite3.Connection,
        job_id: str,
        now: str,
    ) -> str:
        job = QueueStore._require_job_row(conn, job_id)
        status = str(job["status"])
        if status in {s.value for s in TERMINAL_JOB_STATUSES}:
            return status
        if QueueStore._inflight_count(conn, job_id) > 0:
            return status

        if status == JobStatus.STOP_REQUESTED.value:
            QueueStore._mark_remaining_pending_stopped(conn, job_id, now)
            conn.execute(
                "UPDATE jobs SET status = ?, finished_at = ?, updated_at = ? WHERE job_id = ?",
                (JobStatus.STOPPED.value, now, now, job_id),
            )
            QueueStore._record_event(conn, job_id=job_id, event_type="job_stopped", now=now)
            return JobStatus.STOPPED.value

        if status == JobStatus.PAUSE_REQUESTED.value:
            conn.execute(
                "UPDATE jobs SET status = ?, updated_at = ? WHERE job_id = ?",
                (JobStatus.PAUSED.value, now, job_id),
            )
            QueueStore._record_event(conn, job_id=job_id, event_type="job_paused", now=now)
            return JobStatus.PAUSED.value

        item_rows = conn.execute(
            "SELECT status FROM job_items WHERE job_id = ?",
            (job_id,),
        ).fetchall()
        statuses = [str(r["status"]) for r in item_rows]
        if any(s in {ItemStatus.PENDING.value, ItemStatus.RUNNING.value} for s in statuses):
            return status

        failed_count = sum(1 for s in statuses if s in {ItemStatus.FAILED.value, ItemStatus.BLOCKED.value})
        ok_count = sum(1 for s in statuses if s in {ItemStatus.SUCCEEDED.value, ItemStatus.SKIPPED.value})
        if failed_count == 0:
            new_status = JobStatus.COMPLETED.value
        elif ok_count > 0:
            new_status = JobStatus.COMPLETED_WITH_ERRORS.value
        else:
            new_status = JobStatus.FAILED.value
        conn.execute(
            "UPDATE jobs SET status = ?, finished_at = ?, updated_at = ? WHERE job_id = ?",
            (new_status, now, now, job_id),
        )
        QueueStore._record_event(
            conn,
            job_id=job_id,
            event_type="job_finished",
            payload={"status": new_status, "failed_items": failed_count, "ok_items": ok_count},
            now=now,
        )
        return new_status

    # ------------------------------------------------------------------
    # Job creation & inspection
    # ------------------------------------------------------------------
    def create_job(
        self,
        mode: QueueMode | str,
        items: Sequence[Mapping[str, Any]],
        *,
        options: Mapping[str, Any] | None = None,
        stages_override: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Persist a new ordered multi-project queue job and return its snapshot."""
        resolved_mode = normalize_mode(mode)
        stages = (
            validate_stages(stages_override)
            if stages_override is not None
            else validate_stages(stages_for_mode(resolved_mode))
        )
        if not items:
            raise QueueError(
                QueueErrorCode.QUEUE_INVALID_ARGUMENT,
                "Queue job must include at least one project item.",
            )
        opts = dict(options or {})
        try:
            assert_no_inline_secrets(opts)
        except ProjectRunConfigError as exc:
            raise QueueError(
                QueueErrorCode.QUEUE_INVALID_ARGUMENT,
                str(exc),
                details=exc.details,
            ) from exc

        seen_keys: set[str] = set()
        normalized_items: list[dict[str, str]] = []
        for idx, raw in enumerate(items):
            if not isinstance(raw, Mapping):
                raise QueueError(
                    QueueErrorCode.QUEUE_INVALID_ARGUMENT,
                    f"Queue item at index {idx} must be a mapping.",
                )
            project_key = str(raw.get("project_key") or "").strip()
            project_root = str(raw.get("project_root") or "").strip()
            if not project_key or not project_root:
                raise QueueError(
                    QueueErrorCode.QUEUE_INVALID_ARGUMENT,
                    f"Queue item at index {idx} requires project_key and project_root.",
                )
            if project_key in seen_keys:
                raise QueueError(
                    QueueErrorCode.QUEUE_INVALID_ARGUMENT,
                    f"Duplicate project_key in queue job: '{project_key}'.",
                    details={"project_key": project_key},
                )
            seen_keys.add(project_key)
            bound_run_id = str(raw.get("bound_run_id") or "").strip()
            if resolved_mode is QueueMode.CHECK_ONLY:
                if not bound_run_id or bound_run_id.lower() in {"latest", "--latest"}:
                    raise QueueError(
                        QueueErrorCode.QUEUE_CHECK_RUN_ID_REQUIRED,
                        f"Queue mode 'check_only' requires an explicit non-latest bound_run_id for item '{project_key}'.",
                        details={"project_key": project_key, "bound_run_id": bound_run_id},
                    )
            normalized_items.append(
                {
                    "project_id": str(raw.get("project_id") or "").strip(),
                    "project_key": project_key,
                    "project_name": str(raw.get("project_name") or "").strip(),
                    "project_root": project_root,
                    "run_config_path": str(raw.get("run_config_path") or "").strip(),
                    "bound_run_id": bound_run_id,
                }
            )

        job_id = build_job_id()
        now = utcnow_iso()
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO jobs(job_id, mode, status, options_json, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (job_id, resolved_mode.value, JobStatus.PENDING.value, canonical_json(opts), now, now),
            )
            for position, item in enumerate(normalized_items):
                item_id = build_item_id()
                conn.execute(
                    "INSERT INTO job_items("
                    " item_id, job_id, position, project_id, project_key, project_name,"
                    " project_root, run_config_path, bound_run_id, active_run_id,"
                    " status, current_stage, created_at, updated_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        item_id,
                        job_id,
                        position,
                        item["project_id"],
                        item["project_key"],
                        item["project_name"],
                        item["project_root"],
                        item["run_config_path"],
                        item["bound_run_id"],
                        item["bound_run_id"],
                        ItemStatus.PENDING.value,
                        stages[0],
                        now,
                        now,
                    ),
                )
                for stage_order, stage_name in enumerate(stages):
                    conn.execute(
                        "INSERT INTO item_stages("
                        " item_id, job_id, stage_name, stage_order, status, run_id, updated_at"
                        ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            item_id,
                            job_id,
                            stage_name,
                            stage_order,
                            StageStatus.PENDING.value,
                            item["bound_run_id"] if stage_name == "check" else "",
                            now,
                        ),
                    )
            self._record_event(
                conn,
                job_id=job_id,
                event_type="job_created",
                payload={
                    "mode": resolved_mode.value,
                    "item_count": len(normalized_items),
                    "stages": list(stages),
                },
                now=now,
            )
            return self._build_job_snapshot(conn, job_id)

    def _build_job_snapshot(self, conn: sqlite3.Connection, job_id: str) -> dict[str, Any]:
        job = dict(self._require_job_row(conn, job_id))
        job["options"] = _json_load_obj(job.pop("options_json", "{}"))

        item_rows = conn.execute(
            "SELECT * FROM job_items WHERE job_id = ? ORDER BY position ASC",
            (job_id,),
        ).fetchall()
        stage_rows = conn.execute(
            "SELECT * FROM item_stages WHERE job_id = ? ORDER BY item_id ASC, stage_order ASC",
            (job_id,),
        ).fetchall()
        attempt_rows = conn.execute(
            "SELECT * FROM stage_attempts WHERE job_id = ? ORDER BY created_at ASC, ordinal ASC",
            (job_id,),
        ).fetchall()

        attempts_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in attempt_rows:
            att = dict(row)
            att["child_command"] = _json_load_list(att.pop("child_command_json", "[]"))
            att["result"] = _json_load_obj(att.pop("result_json", "{}"))
            attempts_by_key.setdefault((att["item_id"], att["stage_name"]), []).append(att)

        stages_by_item: dict[str, list[dict[str, Any]]] = {}
        for row in stage_rows:
            st = dict(row)
            st["result"] = _json_load_obj(st.pop("result_json", "{}"))
            st["attempts"] = attempts_by_key.get((st["item_id"], st["stage_name"]), [])
            stages_by_item.setdefault(st["item_id"], []).append(st)

        items: list[dict[str, Any]] = []
        counts: dict[str, int] = {
            "total": 0,
            "pending": 0,
            "running": 0,
            "succeeded": 0,
            "failed": 0,
            "blocked": 0,
            "skipped": 0,
            "stopped": 0,
        }
        for row in item_rows:
            item = dict(row)
            item_stages = stages_by_item.get(item["item_id"], [])
            item["stages"] = item_stages
            item["client_token"] = f"queue:{job_id}:{item['item_id']}"
            readiness = ""
            readiness_reason = ""
            valid_translations: dict[str, Any] = {}
            check_conclusion: dict[str, Any] = {}
            quality_warnings: dict[str, Any] = {}
            for st in item_stages:
                res = st.get("result") if isinstance(st.get("result"), dict) else {}
                sname = st.get("stage_name")
                if sname == "prepare" and res:
                    readiness = str(res.get("readiness") or readiness)
                    readiness_reason = str(res.get("readiness_reason") or readiness_reason)
                elif sname == "translate" and res:
                    if not readiness and res.get("readiness"):
                        readiness = str(res.get("readiness") or "")
                        readiness_reason = str(res.get("readiness_reason") or "")
                    if isinstance(res.get("valid_translations"), dict):
                        valid_translations = dict(res["valid_translations"])
                elif sname == "check" and res:
                    if isinstance(res.get("valid_translations"), dict):
                        valid_translations = dict(res["valid_translations"])
                    if isinstance(res.get("check_conclusion"), dict):
                        check_conclusion = dict(res["check_conclusion"])
                    if isinstance(res.get("quality_warnings"), dict):
                        quality_warnings = dict(res["quality_warnings"])
            item["readiness"] = readiness
            item["readiness_reason"] = readiness_reason
            item["valid_translations"] = valid_translations
            item["check_conclusion"] = check_conclusion
            item["quality_warnings"] = quality_warnings
            item["unacknowledged_outcome_unknown"] = self._item_unacknowledged_outcome_unknown(
                conn, str(item["item_id"])
            )
            items.append(item)
            counts["total"] += 1
            st_key = str(item["status"])
            if st_key in counts:
                counts[st_key] += 1

        lease_row = conn.execute(
            "SELECT * FROM worker_leases WHERE lease_key = ?",
            (DEFAULT_WORKER_LEASE_KEY,),
        ).fetchone()
        job["items"] = items
        job["counts"] = counts
        job["worker_lease"] = _row_dict(lease_row)
        job["budget"] = self._build_budget_summary(conn, job_id, job["options"])
        job["pause_code"] = (
            str(job.get("error_code") or "")
            if str(job.get("status") or "") in {JobStatus.PAUSED.value, JobStatus.PAUSE_REQUESTED.value}
            else ""
        )
        return job

    def _item_unacknowledged_outcome_unknown(
        self, conn: sqlite3.Connection, item_id: str
    ) -> list[dict[str, Any]]:
        """Return unacknowledged outcome-unknown evidence records for *item_id*."""
        ledger_rows = conn.execute(
            "SELECT ledger_key, attempt_id, stage_name, category, status, evidence_json, acknowledged_at "
            "FROM queue_cost_ledger WHERE item_id = ? AND status = 'outcome_unknown' "
            "ORDER BY created_at ASC",
            (item_id,),
        ).fetchall()
        evidence: list[dict[str, Any]] = []
        seen_attempts: set[str] = set()
        for row in ledger_rows:
            seen_attempts.add(str(row["attempt_id"]))
            if row["acknowledged_at"] is None:
                ev = _json_load_obj(row["evidence_json"])
                evidence.append(
                    {
                        "source": "ledger",
                        "ledger_key": str(row["ledger_key"]),
                        "attempt_id": str(row["attempt_id"]),
                        "stage_name": str(row["stage_name"]),
                        "category": str(row["category"]),
                        **ev,
                    }
                )
        # Backward compatibility for migrated v1 DBs or attempts without ledger rows.
        att_rows = conn.execute(
            "SELECT attempt_id, stage_name, run_id, error_code, error_message, log_path, child_pid "
            "FROM stage_attempts WHERE item_id = ? AND status = ? ORDER BY created_at ASC",
            (item_id, AttemptStatus.OUTCOME_UNKNOWN.value),
        ).fetchall()
        acked_event_attempts: set[str] = set()
        ev_rows = conn.execute(
            "SELECT payload_json FROM queue_events WHERE item_id = ? AND event_type = 'outcome_unknown_acknowledged'",
            (item_id,),
        ).fetchall()
        for er in ev_rows:
            payload = _json_load_obj(er["payload_json"])
            for aid in payload.get("attempt_ids") or ():
                acked_event_attempts.add(str(aid))
        for row in att_rows:
            aid = str(row["attempt_id"])
            if aid in seen_attempts or aid in acked_event_attempts:
                continue
            evidence.append(
                {
                    "source": "attempt",
                    "attempt_id": aid,
                    "stage_name": str(row["stage_name"]),
                    "run_id": str(row["run_id"] or ""),
                    "error_code": str(row["error_code"] or ""),
                    "error_message": str(row["error_message"] or ""),
                    "log_path": str(row["log_path"] or ""),
                    "child_pid": row["child_pid"],
                }
            )
        return evidence

    def _build_budget_summary(
        self,
        conn: sqlite3.Connection,
        job_id: str,
        options: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        from execution.queue_policy import BILLING_CATEGORY_ORDER

        opts = options if isinstance(options, Mapping) else {}
        raw_budget = opts.get("budget_usd")
        budget_usd: float | None = None
        if raw_budget is not None and not isinstance(raw_budget, bool):
            try:
                parsed_b = float(raw_budget)
                if parsed_b > 0:
                    budget_usd = parsed_b
            except (TypeError, ValueError):
                budget_usd = None

        rows = conn.execute(
            "SELECT * FROM queue_cost_ledger WHERE job_id = ? ORDER BY created_at ASC, ledger_key ASC",
            (job_id,),
        ).fetchall()

        by_category: dict[str, dict[str, Any]] = {
            cat: {
                "category": cat,
                "actual_usd": None,
                "actual_known_entries": 0,
                "reserved_usd": 0.0,
                "estimated_min_usd": None,
                "estimated_max_usd": None,
                "unknown_cost_entries": 0,
                "unknown_outcome_entries": 0,
                "total_tokens": None,
                "currency": "USD",
            }
            for cat in BILLING_CATEGORY_ORDER
        }
        actual_total: float | None = None
        actual_known = 0
        reserved_total = 0.0
        est_min_total: float | None = None
        est_max_total: float | None = None
        unknown_cost_entries = 0
        unknown_outcome_entries = 0
        currencies: set[str] = set()
        entries: list[dict[str, Any]] = []

        for row in rows:
            cat = str(row["category"] or "translation")
            status = str(row["status"] or "")
            cur = str(row["currency"] or "USD").strip().upper() or "USD"
            currencies.add(cur)
            bucket = by_category.setdefault(
                cat,
                {
                    "category": cat,
                    "actual_usd": None,
                    "actual_known_entries": 0,
                    "reserved_usd": 0.0,
                    "estimated_min_usd": None,
                    "estimated_max_usd": None,
                    "unknown_cost_entries": 0,
                    "unknown_outcome_entries": 0,
                    "total_tokens": None,
                    "currency": cur,
                },
            )
            bucket["currency"] = cur
            act = row["actual_usd"]
            resv = float(row["reserved_usd"] or 0.0)
            emin = row["estimated_min_usd"]
            emax = row["estimated_max_usd"]
            tok = row["total_tokens"]

            if status == "reserved":
                reserved_total += resv
                bucket["reserved_usd"] += resv
            elif status == "settled" and act is not None:
                actual_total = (actual_total or 0.0) + float(act)
                actual_known += 1
                bucket["actual_usd"] = (bucket["actual_usd"] or 0.0) + float(act)
                bucket["actual_known_entries"] += 1
            elif status == "unknown_cost":
                reserved_total += resv
                bucket["reserved_usd"] += resv
                if act is not None:
                    actual_total = (actual_total or 0.0) + float(act)
                    actual_known += 1
                    bucket["actual_usd"] = (bucket["actual_usd"] or 0.0) + float(act)
                    bucket["actual_known_entries"] += 1
                unknown_cost_entries += 1
                bucket["unknown_cost_entries"] += 1
            elif status == "outcome_unknown":
                if row["acknowledged_at"] is None:
                    unknown_outcome_entries += 1
                    bucket["unknown_outcome_entries"] += 1

            if status != "released":
                if emin is not None:
                    est_min_total = (est_min_total or 0.0) + float(emin)
                    bucket["estimated_min_usd"] = (bucket["estimated_min_usd"] or 0.0) + float(emin)
                if emax is not None:
                    est_max_total = (est_max_total or 0.0) + float(emax)
                    bucket["estimated_max_usd"] = (bucket["estimated_max_usd"] or 0.0) + float(emax)
                if tok is not None:
                    bucket["total_tokens"] = (bucket["total_tokens"] or 0) + int(tok)

            entry = dict(row)
            entry["evidence"] = _json_load_obj(entry.pop("evidence_json", "{}"))
            entries.append(entry)

        currency = next(iter(currencies)) if len(currencies) == 1 else "USD"
        remaining_budget_usd: float | None = None
        if budget_usd is not None and unknown_cost_entries == 0 and unknown_outcome_entries == 0:
            remaining_budget_usd = budget_usd - ((actual_total or 0.0) + reserved_total)

        return {
            "budget_usd": budget_usd,
            "currency": currency,
            "actual_usd": actual_total,
            "actual_known_entries": actual_known,
            "reserved_usd": reserved_total,
            "estimated_min_usd": est_min_total,
            "estimated_max_usd": est_max_total,
            "unknown_cost_entries": unknown_cost_entries,
            "unknown_outcome_entries": unknown_outcome_entries,
            "remaining_budget_usd": remaining_budget_usd,
            "by_category": by_category,
            "entries": entries,
        }

    def get_job_budget_summary(self, job_id: str) -> dict[str, Any]:
        """Return the persistent idempotent budget ledger summary for *job_id*."""
        with self._conn() as conn:
            job = self._require_job_row(conn, job_id)
            return self._build_budget_summary(conn, job_id, _json_load_obj(job["options_json"]))

    def reserve_attempt_budget(
        self,
        job_id: str,
        item_id: str,
        stage_name: str,
        attempt_id: str,
        *,
        category: str,
        estimated_min_usd: float | None = None,
        estimated_max_usd: float | None = None,
        reserved_usd: float = 0.0,
        pricing_status: str = "unknown",
        currency: str = "USD",
    ) -> None:
        """Idempotently reserve in-flight budget before dispatching a billable attempt."""
        now = utcnow_iso()
        key = f"{attempt_id}:{category}"
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO queue_cost_ledger("
                " ledger_key, job_id, item_id, stage_name, attempt_id, category, status, currency,"
                " estimated_min_usd, estimated_max_usd, reserved_usd, pricing_status, created_at, updated_at"
                ") VALUES (?, ?, ?, ?, ?, ?, 'reserved', ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(ledger_key) DO UPDATE SET"
                " estimated_min_usd = excluded.estimated_min_usd,"
                " estimated_max_usd = excluded.estimated_max_usd,"
                " reserved_usd = CASE WHEN queue_cost_ledger.status = 'reserved' THEN excluded.reserved_usd ELSE queue_cost_ledger.reserved_usd END,"
                " pricing_status = excluded.pricing_status,"
                " updated_at = excluded.updated_at",
                (
                    key,
                    job_id,
                    item_id,
                    stage_name,
                    attempt_id,
                    str(category),
                    str(currency or "USD").upper(),
                    estimated_min_usd,
                    estimated_max_usd,
                    max(0.0, float(reserved_usd or 0.0)),
                    str(pricing_status or "unknown"),
                    now,
                    now,
                ),
            )

    def settle_attempt_budget(
        self,
        job_id: str,
        item_id: str,
        stage_name: str,
        attempt_id: str,
        records: Sequence[Mapping[str, Any]],
        *,
        release_unmentioned_reservations: bool = True,
    ) -> None:
        """Idempotently settle ledger entries for *attempt_id* without double-counting."""
        now = utcnow_iso()
        mentioned_keys: set[str] = set()
        with self._tx() as conn:
            for rec in records:
                cat = str(rec.get("category") or "translation")
                key = f"{attempt_id}:{cat}"
                mentioned_keys.add(key)
                status = str(rec.get("status") or "unknown_cost")
                evidence = dict(rec.get("evidence") or {})
                evidence_json = canonical_json(evidence)
                # Sync snapshots are cumulative per run, including resumed calls.
                # Keep the old evidence but count only the latest cumulative record.
                run_id = evidence.get("run_id")
                if stage_name == "translate" and run_id and status in {"settled", "unknown_cost"}:
                    prior = conn.execute(
                        "SELECT ledger_key, actual_usd FROM queue_cost_ledger "
                        "WHERE job_id = ? AND item_id = ? AND stage_name = ? AND category = ? "
                        "AND ledger_key != ? AND status IN ('settled', 'unknown_cost') "
                        "AND json_extract(evidence_json, '$.run_id') = ?",
                        (job_id, item_id, stage_name, cat, key, run_id),
                    ).fetchall()
                    if any((row["actual_usd"] or 0) > (rec.get("actual_usd") or 0) for row in prior):
                        # A stale replay cannot replace the newer cumulative total.
                        status = "released"
                    else:
                        conn.executemany(
                            "UPDATE queue_cost_ledger SET status = 'released', reserved_usd = 0, "
                            "updated_at = ? WHERE ledger_key = ?",
                            [(now, row["ledger_key"]) for row in prior],
                        )
                conn.execute(
                    "INSERT INTO queue_cost_ledger("
                    " ledger_key, job_id, item_id, stage_name, attempt_id, category, status, currency,"
                    " estimated_min_usd, estimated_max_usd, reserved_usd, actual_usd,"
                    " input_tokens, output_tokens, total_tokens, pricing_status, evidence_json,"
                    " created_at, updated_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(ledger_key) DO UPDATE SET"
                    " status = excluded.status,"
                    " currency = excluded.currency,"
                    " estimated_min_usd = COALESCE(excluded.estimated_min_usd, queue_cost_ledger.estimated_min_usd),"
                    " estimated_max_usd = COALESCE(excluded.estimated_max_usd, queue_cost_ledger.estimated_max_usd),"
                    " reserved_usd = excluded.reserved_usd,"
                    " actual_usd = excluded.actual_usd,"
                    " input_tokens = COALESCE(excluded.input_tokens, queue_cost_ledger.input_tokens),"
                    " output_tokens = COALESCE(excluded.output_tokens, queue_cost_ledger.output_tokens),"
                    " total_tokens = COALESCE(excluded.total_tokens, queue_cost_ledger.total_tokens),"
                    " pricing_status = excluded.pricing_status,"
                    " evidence_json = excluded.evidence_json,"
                    " updated_at = excluded.updated_at",
                    (
                        key,
                        job_id,
                        item_id,
                        stage_name,
                        attempt_id,
                        cat,
                        status,
                        str(rec.get("currency") or "USD").upper(),
                        rec.get("estimated_min_usd"),
                        rec.get("estimated_max_usd"),
                        rec.get("reserved_usd") or 0.0,
                        rec.get("actual_usd"),
                        rec.get("input_tokens"),
                        rec.get("output_tokens"),
                        rec.get("total_tokens"),
                        str(rec.get("pricing_status") or "unknown"),
                        evidence_json,
                        now,
                        now,
                    ),
                )
            if release_unmentioned_reservations:
                existing_res = conn.execute(
                    "SELECT ledger_key FROM queue_cost_ledger WHERE attempt_id = ? AND status = 'reserved'",
                    (attempt_id,),
                ).fetchall()
                for row in existing_res:
                    rkey = str(row["ledger_key"])
                    if rkey not in mentioned_keys:
                        conn.execute(
                            "UPDATE queue_cost_ledger SET status = 'released', reserved_usd = 0.0, updated_at = ? "
                            "WHERE ledger_key = ?",
                            (now, rkey),
                        )

    def release_attempt_budget(self, attempt_id: str, *, reason: str = "") -> None:
        """Release any in-flight reservation for a cleanly aborted/pre-dispatch attempt."""
        now = utcnow_iso()
        with self._tx() as conn:
            conn.execute(
                "UPDATE queue_cost_ledger SET status = 'released', reserved_usd = 0.0, "
                "evidence_json = ?, updated_at = ? WHERE attempt_id = ? AND status = 'reserved'",
                (canonical_json({"release_reason": str(reason or "")}), now, attempt_id),
            )

    def peek_next_stage(self, job_id: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """Return ``(claim_preview, item_snapshot)`` for the next pending stage without claiming."""
        with self._conn() as conn:
            job = self._require_job_row(conn, job_id)
            if str(job["status"]) != JobStatus.RUNNING.value:
                return None
            if self._inflight_count(conn, job_id) > 0:
                return None
            snap = self._build_job_snapshot(conn, job_id)
            runnable = {s.value for s in RUNNABLE_ITEM_STATUSES}
            for item in snap.get("items") or ():
                if str(item.get("status") or "") not in runnable:
                    continue
                for st in item.get("stages") or ():
                    if str(st.get("status") or "") == StageStatus.PENDING.value:
                        preview = {
                            "job_id": job_id,
                            "item_id": str(item["item_id"]),
                            "project_id": str(item.get("project_id") or ""),
                            "project_key": str(item.get("project_key") or ""),
                            "stage_name": str(st["stage_name"]),
                            "mode": str(job["mode"]),
                            "options": snap["options"],
                        }
                        return preview, item
            return None

    def reset_stage_for_safe_retry(
        self,
        attempt_id: str,
        *,
        error_code: str = "",
        error_message: str = "",
        backoff_seconds: float = 0.0,
    ) -> dict[str, Any]:
        """Mark attempt interrupted, release reservation, and reset stage to pending for safe retry."""
        now = utcnow_iso()
        with self._tx() as conn:
            att = conn.execute(
                "SELECT * FROM stage_attempts WHERE attempt_id = ?",
                (attempt_id,),
            ).fetchone()
            if att is None:
                raise QueueError(QueueErrorCode.QUEUE_STORAGE_ERROR, f"Attempt not found: {attempt_id}")
            job_id = str(att["job_id"])
            item_id = str(att["item_id"])
            stage_name = str(att["stage_name"])
            conn.execute(
                "UPDATE stage_attempts SET status = ?, error_code = ?, error_message = ?, finished_at = ? "
                "WHERE attempt_id = ?",
                (AttemptStatus.INTERRUPTED.value, str(error_code or ""), str(error_message or ""), now, attempt_id),
            )
            conn.execute(
                "UPDATE queue_cost_ledger SET status = 'released', reserved_usd = 0.0, updated_at = ? "
                "WHERE attempt_id = ? AND status = 'reserved'",
                (now, attempt_id),
            )
            conn.execute(
                "UPDATE item_stages SET status = ?, error_code = ?, error_message = ?, updated_at = ? "
                "WHERE item_id = ? AND stage_name = ?",
                (StageStatus.PENDING.value, str(error_code or ""), str(error_message or ""), now, item_id, stage_name),
            )
            conn.execute(
                "UPDATE job_items SET status = ?, error_code = ?, error_message = ?, updated_at = ? "
                "WHERE item_id = ?",
                (ItemStatus.PENDING.value, str(error_code or ""), str(error_message or ""), now, item_id),
            )
            self._record_event(
                conn,
                job_id=job_id,
                item_id=item_id,
                stage_name=stage_name,
                event_type="safe_retry_backoff",
                payload={
                    "attempt_id": attempt_id,
                    "error_code": str(error_code or ""),
                    "backoff_seconds": float(backoff_seconds or 0.0),
                },
                now=now,
            )
            return self._build_job_snapshot(conn, job_id)

    def get_job_snapshot(self, job_id: str) -> dict[str, Any]:
        """Return the complete snapshot of *job_id* (items, stages, attempts, counts)."""
        with self._conn() as conn:
            return self._build_job_snapshot(conn, job_id)

    def list_jobs(self, *, limit: int = 20) -> list[dict[str, Any]]:
        """List recent queue jobs with item status counts."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                (max(int(limit), 1),),
            ).fetchall()
            jobs: list[dict[str, Any]] = []
            for row in rows:
                job = dict(row)
                job["options"] = _json_load_obj(job.pop("options_json", "{}"))
                count_rows = conn.execute(
                    "SELECT status, COUNT(*) AS cnt FROM job_items WHERE job_id = ? GROUP BY status",
                    (job["job_id"],),
                ).fetchall()
                counts = {r["status"]: int(r["cnt"]) for r in count_rows}
                counts["total"] = sum(counts.values())
                job["counts"] = counts
                job["pause_code"] = (
                    str(job.get("error_code") or "")
                    if str(job.get("status") or "") in {JobStatus.PAUSED.value, JobStatus.PAUSE_REQUESTED.value}
                    else ""
                )
                job["budget"] = self._build_budget_summary(conn, str(job["job_id"]), job["options"])
                jobs.append(job)
            return jobs

    def list_events(self, job_id: str, *, limit: int = 200) -> list[dict[str, Any]]:
        """Return chronological audit events recorded for *job_id*."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM queue_events WHERE job_id = ? ORDER BY event_seq ASC LIMIT ?",
                (job_id, max(int(limit), 1)),
            ).fetchall()
            events = []
            for row in rows:
                ev = dict(row)
                ev["payload"] = _json_load_obj(ev.pop("payload_json", "{}"))
                events.append(ev)
            return events

    # ------------------------------------------------------------------
    # Worker lease coordination
    # ------------------------------------------------------------------
    def get_worker_lease(self, lease_key: str = DEFAULT_WORKER_LEASE_KEY) -> dict[str, Any] | None:
        """Return the currently stored worker lease row, if any."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM worker_leases WHERE lease_key = ?",
                (lease_key,),
            ).fetchone()
            return _row_dict(row)

    def acquire_worker_lease(
        self,
        worker_id: str,
        worker_pid: int,
        *,
        worker_create_time: float | None = None,
        job_id: str = "",
        lease_key: str = DEFAULT_WORKER_LEASE_KEY,
        ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS,
        pid_alive_fn: Callable[[int, float | None], bool] | None = None,
    ) -> dict[str, Any]:
        """Atomically acquire the worker lease, refusing another live worker."""
        now = utcnow_iso()
        now_dt = _parse_iso(now)
        expires = _lease_expiry(now, ttl_seconds)
        with self._tx() as conn:
            existing = conn.execute(
                "SELECT * FROM worker_leases WHERE lease_key = ?",
                (lease_key,),
            ).fetchone()
            if existing is not None:
                existing_worker = str(existing["worker_id"])
                if existing_worker != worker_id:
                    exp_dt = _parse_iso(str(existing["lease_expires_at"] or ""))
                    lease_unexpired = bool(exp_dt and now_dt and exp_dt > now_dt)
                    pid_alive = False
                    if pid_alive_fn is not None:
                        try:
                            pid_alive = bool(
                                pid_alive_fn(int(existing["worker_pid"]), existing["worker_create_time"])
                            )
                        except Exception:
                            pid_alive = lease_unexpired
                    else:
                        pid_alive = lease_unexpired
                    if pid_alive and lease_unexpired:
                        raise QueueError(
                            QueueErrorCode.QUEUE_WORKER_BUSY,
                            f"Another queue worker ({existing_worker}, pid={existing['worker_pid']}) holds the active lease.",
                            details={
                                "holder_worker_id": existing_worker,
                                "holder_pid": int(existing["worker_pid"]),
                                "holder_job_id": str(existing["job_id"] or ""),
                                "lease_expires_at": str(existing["lease_expires_at"] or ""),
                            },
                        )
                    self._record_event(
                        conn,
                        job_id=job_id or str(existing["job_id"] or ""),
                        event_type="worker_lease_recovered",
                        payload={
                            "previous_worker_id": existing_worker,
                            "previous_pid": int(existing["worker_pid"]),
                            "new_worker_id": worker_id,
                            "new_pid": int(worker_pid),
                        },
                        now=now,
                    )
            conn.execute(
                "INSERT INTO worker_leases("
                " lease_key, worker_id, worker_pid, worker_create_time, job_id,"
                " acquired_at, heartbeat_at, lease_expires_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(lease_key) DO UPDATE SET "
                " worker_id = excluded.worker_id,"
                " worker_pid = excluded.worker_pid,"
                " worker_create_time = excluded.worker_create_time,"
                " job_id = excluded.job_id,"
                " acquired_at = excluded.acquired_at,"
                " heartbeat_at = excluded.heartbeat_at,"
                " lease_expires_at = excluded.lease_expires_at",
                (lease_key, worker_id, int(worker_pid), worker_create_time, job_id, now, now, expires),
            )
            row = conn.execute(
                "SELECT * FROM worker_leases WHERE lease_key = ?",
                (lease_key,),
            ).fetchone()
            return dict(row)

    def renew_worker_lease(
        self,
        worker_id: str,
        *,
        job_id: str | None = None,
        lease_key: str = DEFAULT_WORKER_LEASE_KEY,
        ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS,
    ) -> bool:
        """Extend the lease heartbeat if still owned by *worker_id*."""
        now = utcnow_iso()
        expires = _lease_expiry(now, ttl_seconds)
        with self._tx() as conn:
            if job_id is None:
                cursor = conn.execute(
                    "UPDATE worker_leases SET heartbeat_at = ?, lease_expires_at = ? "
                    "WHERE lease_key = ? AND worker_id = ?",
                    (now, expires, lease_key, worker_id),
                )
            else:
                cursor = conn.execute(
                    "UPDATE worker_leases SET job_id = ?, heartbeat_at = ?, lease_expires_at = ? "
                    "WHERE lease_key = ? AND worker_id = ?",
                    (job_id, now, expires, lease_key, worker_id),
                )
            return cursor.rowcount > 0

    def release_worker_lease(
        self,
        worker_id: str,
        *,
        lease_key: str = DEFAULT_WORKER_LEASE_KEY,
    ) -> None:
        """Release the lease if still owned by *worker_id*."""
        with self._tx() as conn:
            conn.execute(
                "DELETE FROM worker_leases WHERE lease_key = ? AND worker_id = ?",
                (lease_key, worker_id),
            )

    # ------------------------------------------------------------------
    # Execution transitions (serial single-item invariant)
    # ------------------------------------------------------------------
    def mark_job_running(self, job_id: str) -> dict[str, Any]:
        """Transition a runnable job into ``running``."""
        now = utcnow_iso()
        with self._tx() as conn:
            job = self._require_job_row(conn, job_id)
            status = str(job["status"])
            if status in {s.value for s in TERMINAL_JOB_STATUSES}:
                raise QueueError(
                    QueueErrorCode.QUEUE_INVALID_TRANSITION,
                    f"Cannot start terminal queue job '{job_id}' in status '{status}'.",
                    details={"job_id": job_id, "status": status},
                )
            if status == JobStatus.STOP_REQUESTED.value:
                self._finalize_job_if_idle(conn, job_id, now)
                return self._build_job_snapshot(conn, job_id)
            if status != JobStatus.RUNNING.value:
                started_at = job["started_at"] or now
                conn.execute(
                    "UPDATE jobs SET status = ?, started_at = ?, updated_at = ?, pause_reason = '' "
                    "WHERE job_id = ?",
                    (JobStatus.RUNNING.value, started_at, now, job_id),
                )
                self._record_event(
                    conn,
                    job_id=job_id,
                    event_type="job_running",
                    payload={"previous_status": status},
                    now=now,
                )
            return self._build_job_snapshot(conn, job_id)

    def claim_next_stage(self, job_id: str, worker_id: str, *, expected_item_id: str | None = None) -> dict[str, Any] | None:
        """Atomically claim the next pending stage for *job_id*.

        Enforces:
        - Pause boundary: transitions ``pause_requested`` -> ``paused``.
        - Stop boundary: stops remaining pending items/stages and returns ``None``.
        - Serial execution: returns ``None`` if any attempt is already in flight.
        - Never re-claims ``succeeded`` or ``skipped`` stages.
        """
        now = utcnow_iso()
        with self._tx() as conn:
            job = self._require_job_row(conn, job_id)
            status = str(job["status"])
            if status == JobStatus.PAUSE_REQUESTED.value:
                if self._inflight_count(conn, job_id) == 0:
                    conn.execute(
                        "UPDATE jobs SET status = ?, updated_at = ? WHERE job_id = ?",
                        (JobStatus.PAUSED.value, now, job_id),
                    )
                    self._record_event(conn, job_id=job_id, event_type="job_paused", now=now)
                return None
            if status == JobStatus.STOP_REQUESTED.value:
                self._finalize_job_if_idle(conn, job_id, now)
                return None
            if status != JobStatus.RUNNING.value:
                return None
            if self._inflight_count(conn, job_id) > 0:
                return None

            runnable_statuses = tuple(s.value for s in RUNNABLE_ITEM_STATUSES)
            item_rows = conn.execute(
                "SELECT * FROM job_items WHERE job_id = ? AND status IN (?, ?) ORDER BY position ASC",
                (job_id, runnable_statuses[0], runnable_statuses[1]),
            ).fetchall()
            for item_row in item_rows:
                item_id = str(item_row["item_id"])
                stage_row = conn.execute(
                    "SELECT * FROM item_stages WHERE item_id = ? AND status = ? "
                    "ORDER BY stage_order ASC LIMIT 1",
                    (item_id, StageStatus.PENDING.value),
                ).fetchone()
                if stage_row is None:
                    # Item has no pending stages left; finalize if all are ok/skipped.
                    all_stages = conn.execute(
                        "SELECT status FROM item_stages WHERE item_id = ?",
                        (item_id,),
                    ).fetchall()
                    if all(
                        str(r["status"]) in {s.value for s in TERMINAL_STAGE_OK_STATUSES}
                        for r in all_stages
                    ):
                        conn.execute(
                            "UPDATE job_items SET status = ?, updated_at = ? WHERE item_id = ?",
                            (ItemStatus.SUCCEEDED.value, now, item_id),
                        )
                    continue

                stage_name = str(stage_row["stage_name"])
                if expected_item_id is not None and item_id != expected_item_id:
                    # The user skipped/reordered while offline pricing was running.
                    return None
                ordinal = int(stage_row["attempt_count"]) + 1
                attempt_id = build_attempt_id()
                conn.execute(
                    "INSERT INTO stage_attempts("
                    " attempt_id, job_id, item_id, stage_name, ordinal, status, worker_id, created_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        attempt_id,
                        job_id,
                        item_id,
                        stage_name,
                        ordinal,
                        AttemptStatus.CLAIMED.value,
                        worker_id,
                        now,
                    ),
                )
                conn.execute(
                    "UPDATE item_stages SET status = ?, attempt_count = ?, error_code = '', error_message = '', updated_at = ? "
                    "WHERE item_id = ? AND stage_name = ?",
                    (StageStatus.RUNNING.value, ordinal, now, item_id, stage_name),
                )
                conn.execute(
                    "UPDATE job_items SET status = ?, current_stage = ?, error_code = '', error_message = '', updated_at = ? "
                    "WHERE item_id = ?",
                    (ItemStatus.RUNNING.value, stage_name, now, item_id),
                )
                self._record_event(
                    conn,
                    job_id=job_id,
                    item_id=item_id,
                    stage_name=stage_name,
                    event_type="stage_claimed",
                    payload={"attempt_id": attempt_id, "ordinal": ordinal, "worker_id": worker_id},
                    now=now,
                )
                return {
                    "attempt_id": attempt_id,
                    "job_id": job_id,
                    "item_id": item_id,
                    "position": int(item_row["position"]),
                    "project_id": str(item_row["project_id"] or ""),
                    "project_key": str(item_row["project_key"]),
                    "project_name": str(item_row["project_name"] or ""),
                    "project_root": str(item_row["project_root"]),
                    "run_config_path": str(item_row["run_config_path"] or ""),
                    "bound_run_id": str(item_row["bound_run_id"] or ""),
                    "active_run_id": str(item_row["active_run_id"] or ""),
                    "client_token": f"queue:{job_id}:{item_id}",
                    "stage_name": stage_name,
                    "stage_order": int(stage_row["stage_order"]),
                    "ordinal": ordinal,
                    "mode": str(job["mode"]),
                    "options": _json_load_obj(job["options_json"]),
                }

            self._finalize_job_if_idle(conn, job_id, now)
            return None

    def mark_attempt_running(
        self,
        attempt_id: str,
        *,
        child_pid: int,
        child_create_time: float | None = None,
        command_argv: Sequence[str] = (),
        log_path: str = "",
    ) -> dict[str, Any]:
        """Persist spawned child PID metadata immediately after ``Popen``."""
        now = utcnow_iso()
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM stage_attempts WHERE attempt_id = ?",
                (attempt_id,),
            ).fetchone()
            if row is None:
                raise QueueError(
                    QueueErrorCode.QUEUE_STORAGE_ERROR,
                    f"Attempt not found: {attempt_id}",
                )
            conn.execute(
                "UPDATE stage_attempts SET status = ?, child_pid = ?, child_started_at = ?, "
                "child_create_time = ?, child_command_json = ?, log_path = ? WHERE attempt_id = ?",
                (
                    AttemptStatus.RUNNING.value,
                    int(child_pid),
                    now,
                    child_create_time,
                    canonical_json(list(command_argv)),
                    str(log_path or ""),
                    attempt_id,
                ),
            )
            self._record_event(
                conn,
                job_id=str(row["job_id"]),
                item_id=str(row["item_id"]),
                stage_name=str(row["stage_name"]),
                event_type="attempt_spawned",
                payload={"attempt_id": attempt_id, "child_pid": int(child_pid)},
                now=now,
            )
            updated = conn.execute(
                "SELECT * FROM stage_attempts WHERE attempt_id = ?",
                (attempt_id,),
            ).fetchone()
            return dict(updated)

    def complete_attempt(
        self,
        attempt_id: str,
        *,
        status: AttemptStatus | str,
        exit_code: int | None = None,
        run_id: str = "",
        error_code: str = "",
        error_message: str = "",
        result: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Finalize one stage attempt and advance item/job state transactionally."""
        resolved_status = status if isinstance(status, AttemptStatus) else AttemptStatus(str(status))
        now = utcnow_iso()
        res_json = canonical_json(dict(result or {}))
        with self._tx() as conn:
            att = conn.execute(
                "SELECT * FROM stage_attempts WHERE attempt_id = ?",
                (attempt_id,),
            ).fetchone()
            if att is None:
                raise QueueError(
                    QueueErrorCode.QUEUE_STORAGE_ERROR,
                    f"Attempt not found: {attempt_id}",
                )
            job_id = str(att["job_id"])
            item_id = str(att["item_id"])
            stage_name = str(att["stage_name"])
            effective_run_id = str(run_id or att["run_id"] or "").strip()

            conn.execute(
                "UPDATE stage_attempts SET status = ?, exit_code = ?, run_id = ?, "
                "error_code = ?, error_message = ?, result_json = ?, finished_at = ? "
                "WHERE attempt_id = ?",
                (
                    resolved_status.value,
                    exit_code,
                    effective_run_id,
                    str(error_code or ""),
                    str(error_message or ""),
                    res_json,
                    now,
                    attempt_id,
                ),
            )

            if effective_run_id:
                conn.execute(
                    "UPDATE job_items SET active_run_id = ?, updated_at = ? WHERE item_id = ?",
                    (effective_run_id, now, item_id),
                )

            if resolved_status is AttemptStatus.SUCCEEDED:
                conn.execute(
                    "UPDATE item_stages SET status = ?, run_id = CASE WHEN ? != '' THEN ? ELSE run_id END, "
                    "error_code = '', error_message = '', result_json = ?, updated_at = ? "
                    "WHERE item_id = ? AND stage_name = ?",
                    (StageStatus.SUCCEEDED.value, effective_run_id, effective_run_id, res_json, now, item_id, stage_name),
                )
                if stage_name in {"prepare", "translate"} and isinstance(result, Mapping):
                    updated_cfg = str(result.get("updated_run_config_path") or "").strip()
                    if stage_name == "prepare" and updated_cfg:
                        conn.execute(
                            "UPDATE job_items SET run_config_path = ?, updated_at = ? WHERE item_id = ?",
                            (updated_cfg, now, item_id),
                        )
                    if str(result.get("readiness") or "").strip() == "no_translation_needed":
                        skip_json = canonical_json({"skipped_reason": "no_translation_needed"})
                        conn.execute(
                            "UPDATE item_stages SET status = ?, result_json = ?, updated_at = ? "
                            "WHERE item_id = ? AND status = ?",
                            (StageStatus.SKIPPED.value, skip_json, now, item_id, StageStatus.PENDING.value),
                        )
                all_stages = conn.execute(
                    "SELECT status FROM item_stages WHERE item_id = ?",
                    (item_id,),
                ).fetchall()
                ok_values = {s.value for s in TERMINAL_STAGE_OK_STATUSES}
                if all(str(r["status"]) in ok_values for r in all_stages):
                    conn.execute(
                        "UPDATE job_items SET status = ?, error_code = '', error_message = '', updated_at = ? "
                        "WHERE item_id = ?",
                        (ItemStatus.SUCCEEDED.value, now, item_id),
                    )
                else:
                    next_stage = conn.execute(
                        "SELECT stage_name FROM item_stages WHERE item_id = ? AND status = ? "
                        "ORDER BY stage_order ASC LIMIT 1",
                        (item_id, StageStatus.PENDING.value),
                    ).fetchone()
                    conn.execute(
                        "UPDATE job_items SET status = ?, current_stage = ?, updated_at = ? WHERE item_id = ?",
                        (
                            ItemStatus.PENDING.value,
                            str(next_stage["stage_name"]) if next_stage else stage_name,
                            now,
                            item_id,
                        ),
                    )
            elif resolved_status in {AttemptStatus.BLOCKED, AttemptStatus.OUTCOME_UNKNOWN}:
                conn.execute(
                    "UPDATE item_stages SET status = ?, run_id = CASE WHEN ? != '' THEN ? ELSE run_id END, "
                    "error_code = ?, error_message = ?, result_json = ?, updated_at = ? WHERE item_id = ? AND stage_name = ?",
                    (StageStatus.BLOCKED.value, effective_run_id, effective_run_id, str(error_code or ""), str(error_message or ""), res_json, now, item_id, stage_name),
                )
                conn.execute(
                    "UPDATE job_items SET status = ?, error_code = ?, error_message = ?, updated_at = ? "
                    "WHERE item_id = ?",
                    (ItemStatus.BLOCKED.value, str(error_code or ""), str(error_message or ""), now, item_id),
                )
            elif resolved_status is AttemptStatus.INTERRUPTED:
                conn.execute(
                    "UPDATE item_stages SET status = ?, run_id = CASE WHEN ? != '' THEN ? ELSE run_id END, "
                    "error_code = ?, error_message = ?, updated_at = ? WHERE item_id = ? AND stage_name = ?",
                    (StageStatus.PENDING.value, effective_run_id, effective_run_id, str(error_code or ""), str(error_message or ""), now, item_id, stage_name),
                )
                conn.execute(
                    "UPDATE job_items SET status = ?, error_code = ?, error_message = ?, updated_at = ? "
                    "WHERE item_id = ?",
                    (ItemStatus.PENDING.value, str(error_code or ""), str(error_message or ""), now, item_id),
                )
            elif resolved_status is AttemptStatus.CANCELLED:
                conn.execute(
                    "UPDATE item_stages SET status = ?, updated_at = ? WHERE item_id = ? AND stage_name = ?",
                    (StageStatus.STOPPED.value, now, item_id, stage_name),
                )
                conn.execute(
                    "UPDATE job_items SET status = ?, updated_at = ? WHERE item_id = ?",
                    (ItemStatus.STOPPED.value, now, item_id),
                )
            else:
                conn.execute(
                    "UPDATE item_stages SET status = ?, run_id = CASE WHEN ? != '' THEN ? ELSE run_id END, "
                    "error_code = ?, error_message = ?, result_json = ?, updated_at = ? WHERE item_id = ? AND stage_name = ?",
                    (StageStatus.FAILED.value, effective_run_id, effective_run_id, str(error_code or ""), str(error_message or ""), res_json, now, item_id, stage_name),
                )
                conn.execute(
                    "UPDATE job_items SET status = ?, error_code = ?, error_message = ?, updated_at = ? "
                    "WHERE item_id = ?",
                    (ItemStatus.FAILED.value, str(error_code or ""), str(error_message or ""), now, item_id),
                )

            self._record_event(
                conn,
                job_id=job_id,
                item_id=item_id,
                stage_name=stage_name,
                event_type="attempt_completed",
                payload={
                    "attempt_id": attempt_id,
                    "status": resolved_status.value,
                    "exit_code": exit_code,
                    "run_id": effective_run_id,
                    "error_code": str(error_code or ""),
                },
                now=now,
            )
            # Settle before finalization, including the last item and recovered attempts.
            job = self._require_job_row(conn, job_id)
            opts = _json_load_obj(job["options_json"])
            if opts.get("budget_usd") and job["status"] == JobStatus.RUNNING.value:
                from execution.queue_policy import QueuePauseCode

                ledger = self._build_budget_summary(conn, job_id, opts)
                limit = ledger["budget_usd"]
                spent = ledger["actual_usd"] or 0.0
                if limit is not None and (
                    spent > limit + 1e-9 or error_code == "SYNC_RUN_BUDGET_EXHAUSTED"
                ):
                    reason = f"预算不足，已发生 ${spent:.6f}，上限 ${limit:.6f}。已停止后续派发。"
                    conn.execute(
                        "UPDATE jobs SET status = ?, error_code = ?, pause_reason = ? WHERE job_id = ?",
                        (JobStatus.PAUSE_REQUESTED.value, QueuePauseCode.BUDGET_EXCEEDED.value, reason, job_id),
                    )
            self._finalize_job_if_idle(conn, job_id, now)
            return self._build_job_snapshot(conn, job_id)

    def bind_item_active_run_id(
        self,
        item_id: str,
        run_id: str,
        *,
        stage_name: str = "translate",
    ) -> None:
        """Persist the discovered durable Sync ``run_id`` on the item and stage."""
        clean_run_id = str(run_id or "").strip()
        if not clean_run_id:
            return
        now = utcnow_iso()
        with self._tx() as conn:
            row = conn.execute(
                "SELECT job_id FROM job_items WHERE item_id = ?",
                (item_id,),
            ).fetchone()
            if row is None:
                return
            conn.execute(
                "UPDATE job_items SET active_run_id = ?, updated_at = ? WHERE item_id = ?",
                (clean_run_id, now, item_id),
            )
            conn.execute(
                "UPDATE item_stages SET run_id = ?, updated_at = ? WHERE item_id = ? AND stage_name = ?",
                (clean_run_id, now, item_id, stage_name),
            )
            self._record_event(
                conn,
                job_id=str(row["job_id"]),
                item_id=item_id,
                stage_name=stage_name,
                event_type="run_id_bound",
                payload={"run_id": clean_run_id},
                now=now,
            )

    def list_inflight_attempts(self, job_id: str | None = None) -> list[dict[str, Any]]:
        """Return all attempts currently in ``claimed`` or ``running`` status."""
        placeholders = ",".join("?" for _ in INFLIGHT_ATTEMPT_STATUSES)
        values: list[Any] = [s.value for s in INFLIGHT_ATTEMPT_STATUSES]
        sql = f"SELECT * FROM stage_attempts WHERE status IN ({placeholders})"
        if job_id is not None:
            sql += " AND job_id = ?"
            values.append(job_id)
        sql += " ORDER BY created_at ASC"
        with self._conn() as conn:
            rows = conn.execute(sql, values).fetchall()
            result = []
            for row in rows:
                att = dict(row)
                att["child_command"] = _json_load_list(att.pop("child_command_json", "[]"))
                att["result"] = _json_load_obj(att.pop("result_json", "{}"))
                result.append(att)
            return result

    def reconcile_interrupted_attempt(
        self,
        attempt_id: str,
        *,
        reset_to_pending: bool,
        attempt_status: AttemptStatus | str = AttemptStatus.INTERRUPTED,
        error_code: str = "",
        error_message: str = "",
        result: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resolve an interrupted attempt after worker crash/restart."""
        resolved = attempt_status if isinstance(attempt_status, AttemptStatus) else AttemptStatus(str(attempt_status))
        if reset_to_pending:
            return self.complete_attempt(
                attempt_id,
                status=AttemptStatus.INTERRUPTED,
                error_code=error_code,
                error_message=error_message,
                result=result,
            )
        return self.complete_attempt(
            attempt_id,
            status=resolved,
            error_code=error_code,
            error_message=error_message,
            result=result,
        )

    # ------------------------------------------------------------------
    # User & CLI control operations
    # ------------------------------------------------------------------
    def request_pause(self, job_id: str, *, reason: str = "", pause_code: str = "") -> dict[str, Any]:
        """Pause a job immediately if idle, or at the next stage boundary if active."""
        now = utcnow_iso()
        with self._tx() as conn:
            job = self._require_job_row(conn, job_id)
            status = str(job["status"])
            if status in {s.value for s in TERMINAL_JOB_STATUSES}:
                raise QueueError(
                    QueueErrorCode.QUEUE_INVALID_TRANSITION,
                    f"Cannot pause terminal queue job '{job_id}' in status '{status}'.",
                    details={"job_id": job_id, "status": status},
                )
            if status == JobStatus.PAUSED.value:
                return self._build_job_snapshot(conn, job_id)
            if self._inflight_count(conn, job_id) > 0:
                new_status = JobStatus.PAUSE_REQUESTED.value
            else:
                new_status = JobStatus.PAUSED.value
            effective_code = str(pause_code or "").strip() or "QUEUE_PAUSED_MANUAL"
            conn.execute(
                "UPDATE jobs SET status = ?, pause_reason = ?, error_code = ?, updated_at = ? WHERE job_id = ?",
                (new_status, str(reason or ""), effective_code, now, job_id),
            )
            self._record_event(
                conn,
                job_id=job_id,
                event_type="pause_requested" if new_status == JobStatus.PAUSE_REQUESTED.value else "job_paused",
                payload={"reason": str(reason or ""), "pause_code": effective_code},
                now=now,
            )
            return self._build_job_snapshot(conn, job_id)

    def request_resume(self, job_id: str) -> dict[str, Any]:
        """Re-enable a paused job (returns ``pending`` until a worker runs it)."""
        now = utcnow_iso()
        with self._tx() as conn:
            job = self._require_job_row(conn, job_id)
            status = str(job["status"])
            if status in {s.value for s in TERMINAL_JOB_STATUSES} or status == JobStatus.STOP_REQUESTED.value:
                raise QueueError(
                    QueueErrorCode.QUEUE_INVALID_TRANSITION,
                    f"Cannot resume queue job '{job_id}' in status '{status}'.",
                    details={"job_id": job_id, "status": status},
                )
            if status in {JobStatus.PAUSED.value, JobStatus.PAUSE_REQUESTED.value}:
                target = JobStatus.RUNNING.value if self._inflight_count(conn, job_id) > 0 else JobStatus.PENDING.value
                conn.execute(
                    "UPDATE jobs SET status = ?, pause_reason = '', error_code = '', updated_at = ? WHERE job_id = ?",
                    (target, now, job_id),
                )
                self._record_event(conn, job_id=job_id, event_type="job_resumed", payload={"new_status": target}, now=now)
            return self._build_job_snapshot(conn, job_id)

    def request_stop(self, job_id: str, *, reason: str = "") -> dict[str, Any]:
        """Stop dispatching further stages; finalizes immediately if idle."""
        now = utcnow_iso()
        with self._tx() as conn:
            job = self._require_job_row(conn, job_id)
            status = str(job["status"])
            if status in {s.value for s in TERMINAL_JOB_STATUSES}:
                return self._build_job_snapshot(conn, job_id)
            if self._inflight_count(conn, job_id) > 0:
                conn.execute(
                    "UPDATE jobs SET status = ?, stop_reason = ?, updated_at = ? WHERE job_id = ?",
                    (JobStatus.STOP_REQUESTED.value, str(reason or ""), now, job_id),
                )
                self._record_event(
                    conn,
                    job_id=job_id,
                    event_type="stop_requested",
                    payload={"reason": str(reason or "")},
                    now=now,
                )
            else:
                self._mark_remaining_pending_stopped(conn, job_id, now)
                conn.execute(
                    "UPDATE jobs SET status = ?, stop_reason = ?, finished_at = ?, updated_at = ? "
                    "WHERE job_id = ?",
                    (JobStatus.STOPPED.value, str(reason or ""), now, now, job_id),
                )
                self._record_event(
                    conn,
                    job_id=job_id,
                    event_type="job_stopped",
                    payload={"reason": str(reason or "")},
                    now=now,
                )
            return self._build_job_snapshot(conn, job_id)

    def reorder_items(self, job_id: str, item_ids: Sequence[str]) -> dict[str, Any]:
        """Reorder pending items within *job_id*; non-pending items keep their slots."""
        requested = [str(item_id or "").strip() for item_id in item_ids]
        if not requested or any(not i for i in requested):
            raise QueueError(
                QueueErrorCode.QUEUE_REORDER_INVALID,
                "Reorder requires a non-empty list of valid item IDs.",
            )
        if len(set(requested)) != len(requested):
            raise QueueError(
                QueueErrorCode.QUEUE_REORDER_INVALID,
                "Reorder item ID list contains duplicates.",
            )
        now = utcnow_iso()
        with self._tx() as conn:
            job = self._require_job_row(conn, job_id)
            if str(job["status"]) in {s.value for s in TERMINAL_JOB_STATUSES}:
                raise QueueError(
                    QueueErrorCode.QUEUE_INVALID_TRANSITION,
                    f"Cannot reorder items in terminal job '{job_id}'.",
                    details={"job_id": job_id, "status": str(job["status"])},
                )
            rows = conn.execute(
                "SELECT item_id, position, status FROM job_items WHERE job_id = ? ORDER BY position ASC",
                (job_id,),
            ).fetchall()
            by_id = {str(r["item_id"]): r for r in rows}
            for item_id in requested:
                if item_id not in by_id:
                    raise QueueError(
                        QueueErrorCode.QUEUE_REORDER_INVALID,
                        f"Item '{item_id}' does not belong to job '{job_id}'.",
                        details={"job_id": job_id, "item_id": item_id},
                    )
                if str(by_id[item_id]["status"]) != ItemStatus.PENDING.value:
                    raise QueueError(
                        QueueErrorCode.QUEUE_REORDER_INVALID,
                        f"Only pending items can be reordered (item '{item_id}' is '{by_id[item_id]['status']}').",
                        details={"job_id": job_id, "item_id": item_id, "status": str(by_id[item_id]["status"])},
                    )
            pending_ids = [str(r["item_id"]) for r in rows if str(r["status"]) == ItemStatus.PENDING.value]
            fixed_ids = [str(r["item_id"]) for r in rows if str(r["status"]) != ItemStatus.PENDING.value]
            remaining_pending = [i for i in pending_ids if i not in set(requested)]
            new_order = [*fixed_ids, *requested, *remaining_pending]
            for pos, item_id in enumerate(new_order):
                conn.execute(
                    "UPDATE job_items SET position = ?, updated_at = ? WHERE item_id = ?",
                    (pos, now, item_id),
                )
            self._record_event(
                conn,
                job_id=job_id,
                event_type="items_reordered",
                payload={"requested_order": requested},
                now=now,
            )
            return self._build_job_snapshot(conn, job_id)

    def skip_item(self, job_id: str, item_id: str, *, reason: str = "") -> dict[str, Any]:
        """Skip a pending, failed, or blocked item while preserving succeeded stages."""
        now = utcnow_iso()
        with self._tx() as conn:
            self._require_job_row(conn, job_id)
            item = self._require_item_row(conn, job_id, item_id)
            status = str(item["status"])
            if status not in {
                ItemStatus.PENDING.value,
                ItemStatus.FAILED.value,
                ItemStatus.BLOCKED.value,
            }:
                raise QueueError(
                    QueueErrorCode.QUEUE_INVALID_TRANSITION,
                    f"Cannot skip item '{item_id}' in status '{status}'.",
                    details={"job_id": job_id, "item_id": item_id, "status": status},
                )
            conn.execute(
                "UPDATE item_stages SET status = ?, updated_at = ? "
                "WHERE item_id = ? AND status != ?",
                (StageStatus.SKIPPED.value, now, item_id, StageStatus.SUCCEEDED.value),
            )
            conn.execute(
                "UPDATE job_items SET status = ?, skip_reason = ?, error_code = '', error_message = '', updated_at = ? "
                "WHERE item_id = ?",
                (ItemStatus.SKIPPED.value, str(reason or ""), now, item_id),
            )
            self._record_event(
                conn,
                job_id=job_id,
                item_id=item_id,
                event_type="item_skipped",
                payload={"previous_status": status, "reason": str(reason or "")},
                now=now,
            )
            self._finalize_job_if_idle(conn, job_id, now)
            return self._build_job_snapshot(conn, job_id)

    def _reset_item_for_retry(self, conn: sqlite3.Connection, item_row: sqlite3.Row, now: str) -> None:
        item_id = str(item_row["item_id"])
        reset_values = tuple(s.value for s in RESETTABLE_STAGE_STATUSES)
        placeholders = ",".join("?" for _ in reset_values)
        conn.execute(
            f"UPDATE item_stages SET status = ?, error_code = '', error_message = '', updated_at = ? "
            f"WHERE item_id = ? AND status IN ({placeholders})",
            (StageStatus.PENDING.value, now, item_id, *reset_values),
        )
        next_stage = conn.execute(
            "SELECT stage_name FROM item_stages WHERE item_id = ? AND status = ? "
            "ORDER BY stage_order ASC LIMIT 1",
            (item_id, StageStatus.PENDING.value),
        ).fetchone()
        conn.execute(
            "UPDATE job_items SET status = ?, current_stage = ?, error_code = '', error_message = '', updated_at = ? "
            "WHERE item_id = ?",
            (
                ItemStatus.PENDING.value,
                str(next_stage["stage_name"]) if next_stage else str(item_row["current_stage"]),
                now,
                item_id,
            ),
        )

    def _acknowledge_outcome_unknown(
        self,
        conn: sqlite3.Connection,
        job_id: str,
        item_id: str,
        evidence: Sequence[Mapping[str, Any]],
        now: str,
    ) -> None:
        attempt_ids = sorted({str(e.get("attempt_id") or "") for e in evidence if e.get("attempt_id")})
        conn.execute(
            "UPDATE queue_cost_ledger SET acknowledged_at = ?, updated_at = ? "
            "WHERE item_id = ? AND status = 'outcome_unknown' AND acknowledged_at IS NULL",
            (now, now, item_id),
        )
        self._record_event(
            conn,
            job_id=job_id,
            item_id=item_id,
            event_type="outcome_unknown_acknowledged",
            payload={"attempt_ids": attempt_ids, "evidence_count": len(evidence)},
            now=now,
        )

    def retry_item(
        self,
        job_id: str,
        item_id: str,
        *,
        ack_unknown_billing: bool = False,
    ) -> dict[str, Any]:
        """Reset unfinished stages of one failed/blocked item; guard outcome_unknown."""
        now = utcnow_iso()
        with self._tx() as conn:
            job = self._require_job_row(conn, job_id)
            if str(job["status"]) in {JobStatus.STOPPED.value, JobStatus.STOP_REQUESTED.value}:
                raise QueueError(
                    QueueErrorCode.QUEUE_INVALID_TRANSITION,
                    f"Cannot retry item in stopped job '{job_id}'.",
                    details={"job_id": job_id, "status": str(job["status"])},
                )
            item = self._require_item_row(conn, job_id, item_id)
            if str(item["status"]) not in {s.value for s in RETRYABLE_ITEM_STATUSES}:
                raise QueueError(
                    QueueErrorCode.QUEUE_INVALID_TRANSITION,
                    f"Cannot retry item '{item_id}' in status '{item['status']}'.",
                    details={"job_id": job_id, "item_id": item_id, "status": str(item["status"])},
                )
            unknown_evidence = self._item_unacknowledged_outcome_unknown(conn, item_id)
            if unknown_evidence:
                if not ack_unknown_billing:
                    raise QueueError(
                        QueueErrorCode.QUEUE_OUTCOME_UNKNOWN_ACK_REQUIRED,
                        f"Item '{item_id}' has unacknowledged outcome_unknown evidence; pass ack_unknown_billing=True to confirm duplicate-billing risk.",
                        details={"job_id": job_id, "item_ids": [item_id], "evidence": unknown_evidence},
                    )
                self._acknowledge_outcome_unknown(conn, job_id, item_id, unknown_evidence, now)
            self._reset_item_for_retry(conn, item, now)
            if str(job["status"]) in {JobStatus.COMPLETED_WITH_ERRORS.value, JobStatus.FAILED.value}:
                conn.execute(
                    "UPDATE jobs SET status = ?, finished_at = NULL, updated_at = ? WHERE job_id = ?",
                    (JobStatus.PENDING.value, now, job_id),
                )
            self._record_event(
                conn,
                job_id=job_id,
                item_id=item_id,
                event_type="item_retried",
                payload={"ack_unknown_billing": bool(ack_unknown_billing)},
                now=now,
            )
            return self._build_job_snapshot(conn, job_id)

    def retry_failed_items(
        self,
        job_id: str,
        *,
        ack_unknown_billing: bool = False,
    ) -> dict[str, Any]:
        """Reset unfinished stages of all failed/blocked items in *job_id*; guard outcome_unknown."""
        now = utcnow_iso()
        with self._tx() as conn:
            job = self._require_job_row(conn, job_id)
            if str(job["status"]) in {JobStatus.STOPPED.value, JobStatus.STOP_REQUESTED.value}:
                raise QueueError(
                    QueueErrorCode.QUEUE_INVALID_TRANSITION,
                    f"Cannot retry items in stopped job '{job_id}'.",
                    details={"job_id": job_id, "status": str(job["status"])},
                )
            retry_values = tuple(s.value for s in RETRYABLE_ITEM_STATUSES)
            rows = conn.execute(
                "SELECT * FROM job_items WHERE job_id = ? AND status IN (?, ?) ORDER BY position ASC",
                (job_id, retry_values[0], retry_values[1]),
            ).fetchall()
            if not rows:
                raise QueueError(
                    QueueErrorCode.QUEUE_INVALID_TRANSITION,
                    f"No failed or blocked items to retry in job '{job_id}'.",
                    details={"job_id": job_id},
                )
            blocked_ids: list[str] = []
            all_evidence: list[dict[str, Any]] = []
            evidence_by_item: dict[str, list[dict[str, Any]]] = {}
            for row in rows:
                iid = str(row["item_id"])
                ev = self._item_unacknowledged_outcome_unknown(conn, iid)
                if ev:
                    blocked_ids.append(iid)
                    evidence_by_item[iid] = ev
                    all_evidence.extend(ev)
            if blocked_ids and not ack_unknown_billing:
                raise QueueError(
                    QueueErrorCode.QUEUE_OUTCOME_UNKNOWN_ACK_REQUIRED,
                    f"Item(s) {blocked_ids} have unacknowledged outcome_unknown evidence; confirm duplicate-billing risk before retrying.",
                    details={"job_id": job_id, "item_ids": blocked_ids, "evidence": all_evidence},
                )
            retried_ids: list[str] = []
            for row in rows:
                iid = str(row["item_id"])
                if iid in evidence_by_item:
                    self._acknowledge_outcome_unknown(conn, job_id, iid, evidence_by_item[iid], now)
                self._reset_item_for_retry(conn, row, now)
                retried_ids.append(iid)
            if str(job["status"]) in {JobStatus.COMPLETED_WITH_ERRORS.value, JobStatus.FAILED.value}:
                conn.execute(
                    "UPDATE jobs SET status = ?, finished_at = NULL, updated_at = ? WHERE job_id = ?",
                    (JobStatus.PENDING.value, now, job_id),
                )
            self._record_event(
                conn,
                job_id=job_id,
                event_type="failed_items_retried",
                payload={"item_ids": retried_ids, "ack_unknown_billing": bool(ack_unknown_billing)},
                now=now,
            )
            return self._build_job_snapshot(conn, job_id)
