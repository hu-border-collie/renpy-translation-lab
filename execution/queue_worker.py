"""Independent background worker, crash recovery, and shared QueueService (#718).

Runs queued Ren'Py projects serially in isolated child subprocesses built on
P1 (:mod:`execution.project_run_config`), guarded against double-start by both
an OS kernel file lock (``worker.lock``) and a SQLite worker lease.

Can be executed as a standalone detached process::

    python -m execution.queue_worker --queue-db path/to/queue.sqlite3 --job-id <JOB_ID>
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Protocol, Sequence
import uuid

from execution import project_run_config as prc
from execution.queue_contracts import (
    TERMINAL_JOB_STATUSES,
    AttemptStatus,
    JobStatus,
    QueueError,
    QueueErrorCode,
    QueueMode,
    normalize_mode,
)
from execution.queue_store import (
    DEFAULT_LEASE_TTL_SECONDS,
    QueueStore,
    default_queue_db_path,
)
from foundation import atomic_io, cli_contract

_CREATE_TIME_TOLERANCE_SECONDS = 2.0
_DEFAULT_POLL_INTERVAL_SECONDS = 0.2
_DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 5.0


def _tool_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_worker_id() -> str:
    return f"worker-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def _sanitized_child_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("GAME_ROOT", None)
    env.pop("SA_GAME_ROOT", None)
    env.pop("REN_QUEUE_PROFILE", None)
    env.pop("REN_QUEUE_REMAINING_USD", None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def get_process_create_time(pid: int) -> float | None:
    """Return a best-effort process creation timestamp for PID-reuse detection."""
    if pid <= 0:
        return None
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        process_query_limited = 0x1000
        handle = kernel32.OpenProcess(process_query_limited, False, int(pid))
        if not handle:
            return None
        try:
            creation = wintypes.FILETIME()
            exit_time = wintypes.FILETIME()
            kernel_time = wintypes.FILETIME()
            user_time = wintypes.FILETIME()
            ok = kernel32.GetProcessTimes(
                handle,
                ctypes.byref(creation),
                ctypes.byref(exit_time),
                ctypes.byref(kernel_time),
                ctypes.byref(user_time),
            )
            if not ok:
                return None
            ticks = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
            # Convert Windows 100ns ticks since 1601-01-01 to Unix epoch seconds.
            return (ticks / 10_000_000.0) - 11_644_473_600.0
        finally:
            kernel32.CloseHandle(handle)
    stat_path = Path(f"/proc/{int(pid)}/stat")
    if stat_path.is_file():
        try:
            raw = stat_path.read_text(encoding="utf-8", errors="ignore")
            rparen = raw.rfind(")")
            if rparen != -1:
                fields = raw[rparen + 2 :].split()
                if len(fields) > 19:
                    ticks = float(fields[19])
                    clk_tck = float(os.sysconf(os.sysconf_names["SC_CLK_TCK"]))
                    return ticks / clk_tck
        except (OSError, ValueError, KeyError):
            return None
    return None


def _read_proc_stat_state(pid: int, *, proc_root: Path = Path("/proc")) -> str | None:
    """Return the Linux /proc/<pid>/stat single-char process state, or None if unavailable."""
    stat_path = proc_root / str(int(pid)) / "stat"
    if not stat_path.is_file():
        return None
    try:
        raw = stat_path.read_text(encoding="utf-8", errors="ignore")
        rparen = raw.rfind(")")
        if rparen == -1:
            return None
        fields = raw[rparen + 2 :].split()
        return fields[0] if fields else None
    except OSError:
        return None


def is_process_alive(
    pid: int | None,
    expected_create_time: float | None = None,
) -> bool:
    """Return True if *pid* is currently running (and matches *expected_create_time*)."""
    if pid is None or int(pid) <= 0:
        return False
    target_pid = int(pid)
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        process_query_limited = 0x1000
        still_active = 259
        handle = kernel32.OpenProcess(process_query_limited, False, target_pid)
        if not handle:
            return False
        try:
            exit_code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            if int(exit_code.value) != still_active:
                return False
        finally:
            kernel32.CloseHandle(handle)
    else:
        try:
            os.kill(target_pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        except OSError:
            return False
        proc_state = _read_proc_stat_state(target_pid)
        if proc_state in {"Z", "X", "x"}:
            return False

    if expected_create_time is not None:
        actual = get_process_create_time(target_pid)
        if actual is not None and abs(actual - float(expected_create_time)) > _CREATE_TIME_TOLERANCE_SECONDS:
            return False
    return True


def attempt_artifact_paths(db_path: Path | str, attempt_id: str) -> tuple[Path, Path, Path]:
    """Return ``(attempt_dir, result_json_path, stdio_log_path)`` for *attempt_id*."""
    attempt_dir = Path(db_path).resolve().parent / "attempts" / str(attempt_id)
    return attempt_dir, attempt_dir / "result.json", attempt_dir / "stdio.log"


def _parse_result_envelope_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8-sig")
        return cli_contract.parse_result_envelope(text)
    except (OSError, ValueError, UnicodeError):
        return None


def _outcome_from_envelope(
    envelope: Mapping[str, Any],
    *,
    exit_code: int | None = None,
) -> tuple[AttemptStatus, str, str, str, dict[str, Any]]:
    """Map a parsed CLI JSON result envelope to ``(status, run_id, error_code, error_message, result)``."""
    result = envelope.get("result") if isinstance(envelope.get("result"), Mapping) else {}
    run_id = str(result.get("run_id") or "").strip()
    if envelope.get("ok"):
        status_text = str(envelope.get("status") or "").strip().lower()
        if status_text == "outcome_unknown":
            return (
                AttemptStatus.OUTCOME_UNKNOWN,
                run_id,
                str(result.get("error_code") or QueueErrorCode.QUEUE_TRANSLATE_OUTCOME_UNKNOWN.value),
                str(
                    result.get("error_message")
                    or f"Stage reported outcome_unknown for run '{run_id}'."
                ),
                dict(result),
            )
        if status_text in {"blocked", "block"}:
            return (
                AttemptStatus.BLOCKED,
                run_id,
                str(result.get("error_code") or "STAGE_REPORTED_BLOCKED"),
                str(
                    result.get("error_message")
                    or result.get("readiness_reason")
                    or f"Stage reported blocked status ({status_text})."
                ),
                dict(result),
            )
        if status_text in {"failed", "partial_failure", "cancelled"}:
            return (
                AttemptStatus.FAILED,
                run_id,
                str(result.get("error_code") or "STAGE_REPORTED_FAILED"),
                str(
                    result.get("error_message")
                    or f"Stage reported failed status ({status_text})."
                ),
                dict(result),
            )
        return AttemptStatus.SUCCEEDED, run_id, "", "", dict(result)
    error = envelope.get("error") if isinstance(envelope.get("error"), Mapping) else {}
    err_code = str(error.get("code") or "STAGE_COMMAND_FAILED")
    err_msg = str(error.get("message") or f"Stage command failed (exit_code={exit_code}).")
    if err_code in {QueueErrorCode.QUEUE_TRANSLATE_OUTCOME_UNKNOWN.value, "SYNC_RUN_OUTCOME_UNKNOWN", QueueErrorCode.QUEUE_ATTEMPT_OUTCOME_UNKNOWN.value}:
        return AttemptStatus.OUTCOME_UNKNOWN, run_id, err_code, err_msg, dict(result)
    if "BLOCK" in err_code or "MISMATCH" in err_code or "FORBIDDEN" in err_code or "SNAPSHOT" in err_code:
        return AttemptStatus.BLOCKED, run_id, err_code, err_msg, dict(result)
    return AttemptStatus.FAILED, run_id, err_code, err_msg, dict(result)


@dataclass(frozen=True)
class StageExecutionResult:
    """Normalized outcome returned by a stage runner."""

    status: AttemptStatus
    exit_code: int | None = None
    run_id: str = ""
    error_code: str = ""
    error_message: str = ""
    result: Mapping[str, Any] | None = None


class StageRunner(Protocol):
    """Protocol implemented by subprocess and fake test stage runners."""

    def run(
        self,
        claim: Mapping[str, Any],
        *,
        on_spawn: Callable[[int, float | None, Sequence[str], str], None],
        on_heartbeat: Callable[[], None],
    ) -> StageExecutionResult:
        ...


class SubprocessStageRunner:
    """Default P2 runner executing each stage via isolated P1 CLI subprocesses."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        python_exe: str | None = None,
        script_path: Path | str | None = None,
        poll_interval: float = _DEFAULT_POLL_INTERVAL_SECONDS,
        heartbeat_interval: float = _DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    ) -> None:
        self.db_path = Path(db_path).resolve()
        self.python_exe = python_exe or sys.executable
        self.script_path = (
            Path(script_path).resolve()
            if script_path is not None
            else _tool_root() / "gemini_translate_batch.py"
        )
        self.poll_interval = float(poll_interval)
        self.heartbeat_interval = float(heartbeat_interval)

    def _build_command(
        self,
        claim: Mapping[str, Any],
        result_path: Path,
        attempt_dir: Path | None = None,
    ) -> tuple[str, list[str]]:
        stage_name = str(claim["stage_name"])
        run_config_path = str(claim.get("run_config_path") or "").strip()
        if not run_config_path:
            raise QueueError(
                QueueErrorCode.QUEUE_INVALID_ARGUMENT,
                f"Queue item '{claim['item_id']}' is missing run_config_path.",
                details={"item_id": claim["item_id"], "stage_name": stage_name},
            )
        base_opts = [
            "--run-config",
            run_config_path,
            "--output",
            "json",
            "--non-interactive",
            "--output-file",
            str(result_path),
        ]
        if stage_name == "prepare":
            command = "queue-prepare"
            options = claim.get("options") if isinstance(claim.get("options"), Mapping) else {}
            prep_opts = options.get("prepare") if isinstance(options.get("prepare"), Mapping) else {}
            prep_args: list[str] = []
            if prep_opts.get("local_only") is False:
                prep_args.append("--allow-billable-context")
            else:
                prep_args.append("--local-only")
            tp = str(prep_opts.get("template_protection") or "").strip().lower()
            if tp in {"isolate", "block"}:
                prep_args.extend(["--template-protection", tp])
            for opt_key, flag in (
                ("enable_keywords", "--enable-keywords"),
                ("enable_project_analysis", "--enable-project-analysis"),
                ("enable_source_index", "--enable-source-index"),
                ("enable_rag", "--enable-rag"),
                ("require_credentials", "--require-credentials"),
            ):
                if prep_opts.get(opt_key):
                    prep_args.append(flag)
            args = [*prep_args, *base_opts]
        elif stage_name == "translate":
            command = "queue-translate"
            options = claim.get("options") if isinstance(claim.get("options"), Mapping) else {}
            model_override = str(options.get("model_override") or "").strip()
            client_token = str(
                claim.get("client_token")
                or f"queue:{claim.get('job_id', '')}:{claim.get('item_id', '')}"
            ).strip()
            existing_run_id = str(
                claim.get("active_run_id") or claim.get("bound_run_id") or ""
            ).strip()
            tx_args = ["--client-token", client_token]
            if model_override:
                tx_args.extend(["--profile", model_override])
            if attempt_dir is not None:
                tx_args.extend(["--run-id-file", str(attempt_dir / "run_id.json")])
            if existing_run_id:
                tx_args.extend(["--run-id", existing_run_id])
            args = [*tx_args, *base_opts]
        elif stage_name == "check":
            target_run_id = str(claim.get("bound_run_id") or claim.get("active_run_id") or "").strip()
            if not target_run_id or target_run_id.lower() in {"latest", "--latest"}:
                raise QueueError(
                    QueueErrorCode.QUEUE_CHECK_RUN_ID_REQUIRED,
                    f"Queue 'check' stage for item '{claim['item_id']}' requires an explicit durable Sync run_id.",
                    details={"item_id": claim["item_id"], "stage_name": stage_name},
                )
            command = "queue-check"
            args = ["--run-id", target_run_id, *base_opts]
        else:
            raise QueueError(
                QueueErrorCode.QUEUE_INVALID_ARGUMENT,
                f"Unsupported queue stage '{stage_name}'.",
            )
        # Enforce P1's isolated command allowlist & non-writeback rule unconditionally.
        try:
            prc.validate_isolated_command(command)
        except prc.ProjectRunConfigError as exc:
            raise QueueError(
                QueueErrorCode.QUEUE_WRITEBACK_FORBIDDEN
                if exc.code == prc.ERROR_WRITEBACK_FORBIDDEN
                else QueueErrorCode.QUEUE_INVALID_ARGUMENT,
                str(exc),
                details=exc.details,
            ) from exc
        return command, args

    def run(
        self,
        claim: Mapping[str, Any],
        *,
        on_spawn: Callable[[int, float | None, Sequence[str], str], None],
        on_heartbeat: Callable[[], None],
    ) -> StageExecutionResult:
        attempt_dir, result_path, log_path = attempt_artifact_paths(
            self.db_path, str(claim["attempt_id"])
        )
        attempt_dir.mkdir(parents=True, exist_ok=True)
        try:
            command, args = self._build_command(claim, result_path, attempt_dir=attempt_dir)
        except QueueError as exc:
            return StageExecutionResult(
                status=AttemptStatus.BLOCKED,
                error_code=exc.code.value,
                error_message=str(exc),
            )

        argv = [self.python_exe, str(self.script_path), command, *args]
        env = _sanitized_child_env()
        if command == "queue-prepare":
            env["REN_QUEUE_PROFILE"] = str((claim.get("options") or {}).get("model_override") or "").strip()
        if command == "queue-translate" and claim.get("remaining_usd") is not None:
            env["REN_QUEUE_REMAINING_USD"] = str(claim["remaining_usd"])
        with log_path.open("wb") as log_handle:
            proc = subprocess.Popen(
                argv,
                cwd=str(_tool_root()),
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
            create_time = get_process_create_time(proc.pid)
            on_spawn(proc.pid, create_time, argv, str(log_path))
            last_hb = time.monotonic()
            while proc.poll() is None:
                time.sleep(self.poll_interval)
                now = time.monotonic()
                if now - last_hb >= self.heartbeat_interval:
                    on_heartbeat()
                    last_hb = now
            exit_code = int(proc.returncode or 0)

        envelope = _parse_result_envelope_file(result_path)
        if envelope is not None:
            status, run_id, err_code, err_msg, result = _outcome_from_envelope(
                envelope, exit_code=exit_code
            )
            return StageExecutionResult(
                status=status,
                exit_code=exit_code,
                run_id=run_id,
                error_code=err_code,
                error_message=err_msg,
                result=result,
            )
        if exit_code == 0:
            return StageExecutionResult(status=AttemptStatus.SUCCEEDED, exit_code=0)
        return StageExecutionResult(
            status=AttemptStatus.FAILED,
            exit_code=exit_code,
            error_code="STAGE_EXIT_NONZERO",
            error_message=f"Stage subprocess exited with code {exit_code} without result.json.",
        )


def _offline_translation_estimate(item: Mapping[str, Any], options: Mapping[str, Any]) -> dict[str, Any]:
    """Price an isolated Sync plan before claiming a budgeted translation."""
    from execution import queue_policy

    args = ["--strategy", "sync", "--output", "json", "--non-interactive"]
    profile = str(options.get("model_override") or "").strip()
    if profile:
        args.extend(["--profile", profile])
    try:
        cfg = prc.load_project_run_config(item["run_config_path"])
        response = prc.run_isolated_renpy_command(
            cfg, "translate-preflight", command_args=args,
        )
        envelope = response.envelope or {}
    except (OSError, ValueError):
        envelope = {}
    payload = envelope.get("result") if envelope.get("ok") else None
    cost = (payload or {}).get("cost") or {}
    if cost.get("reason") == "no_requests" and (payload.get("counts") or {}).get("pending_items") == 0:
        cost = {"status": "known", "estimated_cost_max": 0.0}
    return queue_policy.estimate_stage_dispatch(
        {"stage_name": "translate"}, {}, job_options={"stage_estimates": {"translate": cost}},
    )


class QueueWorker:
    """Single-worker serial executor with kernel lock, SQLite lease, and recovery."""

    def __init__(
        self,
        store: QueueStore,
        *,
        worker_id: str | None = None,
        stage_runner: StageRunner | None = None,
        lease_ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS,
        pid_alive_fn: Callable[[int | None, float | None], bool] = is_process_alive,
        recovery_poll_interval: float = 0.2,
        sleep_fn: Callable[[float], None] = time.sleep,
        budget_estimator: Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]] | None = None,
    ) -> None:
        self.store = store
        self.worker_id = worker_id or _default_worker_id()
        self.stage_runner = stage_runner or SubprocessStageRunner(store.db_path)
        self.lease_ttl_seconds = float(lease_ttl_seconds)
        self.pid_alive_fn = pid_alive_fn
        self.recovery_poll_interval = float(recovery_poll_interval)
        self.sleep_fn = sleep_fn
        self.budget_estimator = budget_estimator

    @property
    def lock_path(self) -> Path:
        return self.store.db_path.parent / "worker.lock"

    def _recover_attempt(self, attempt: Mapping[str, Any]) -> None:
        attempt_id = str(attempt["attempt_id"])
        status = str(attempt["status"])
        stage_name = str(attempt["stage_name"])
        child_pid = attempt.get("child_pid")
        child_create_time = attempt.get("child_create_time")
        _, result_path, _ = attempt_artifact_paths(self.store.db_path, attempt_id)

        if status == AttemptStatus.CLAIMED.value or child_pid is None:
            self.store.release_attempt_budget(attempt_id, reason="worker_restart_before_spawn")
            self.store.reconcile_interrupted_attempt(
                attempt_id,
                reset_to_pending=True,
                attempt_status=AttemptStatus.INTERRUPTED,
                error_code="WORKER_RESTART_BEFORE_SPAWN",
                error_message="Worker stopped after claim and before recording child PID; reset to pending.",
            )
            return

        # Wait for a still-living child subprocess rather than spawning a duplicate.
        last_hb = time.monotonic()
        while self.pid_alive_fn(int(child_pid), child_create_time):
            time.sleep(self.recovery_poll_interval)
            now = time.monotonic()
            if now - last_hb >= max(self.lease_ttl_seconds / 4.0, 1.0):
                self.store.renew_worker_lease(
                    self.worker_id,
                    job_id=str(attempt["job_id"]),
                    ttl_seconds=self.lease_ttl_seconds,
                )
                last_hb = now

        envelope = _parse_result_envelope_file(result_path)
        if envelope is not None:
            from execution import queue_policy

            att_status, run_id, err_code, err_msg, result = _outcome_from_envelope(envelope)
            cost_records = queue_policy.extract_attempt_cost_records(
                stage_name,
                attempt_id,
                result,
                attempt_status=att_status,
                error_code=err_code,
                error_message=err_msg,
                log_path=str(attempt.get("log_path") or ""),
                child_pid=int(child_pid) if child_pid is not None else None,
            )
            self.store.settle_attempt_budget(
                str(attempt["job_id"]),
                str(attempt["item_id"]),
                stage_name,
                attempt_id,
                cost_records,
            )
            self.store.complete_attempt(
                attempt_id,
                status=att_status,
                run_id=run_id,
                error_code=err_code,
                error_message=err_msg,
                result=result,
            )
            return

        if stage_name == "translate":
            from execution import queue_execution

            job_id = str(attempt["job_id"])
            item_id = str(attempt["item_id"])
            attempt_dir, _, _ = attempt_artifact_paths(self.store.db_path, attempt_id)
            run_id_file_val = queue_execution._read_run_id_file(str(attempt_dir / "run_id.json"))
            job_snap = self.store.get_job_snapshot(job_id)
            item_row = next((it for it in job_snap.get("items") or () if it.get("item_id") == item_id), None)
            run_config_path = str((item_row or {}).get("run_config_path") or "").strip()
            client_token = str(
                (item_row or {}).get("client_token") or queue_execution.build_queue_client_token(job_id, item_id)
            ).strip()
            active_run_id = str((item_row or {}).get("active_run_id") or "").strip()

            loaded_cfg = None
            if run_config_path and Path(run_config_path).is_file():
                try:
                    loaded_cfg = prc.load_project_run_config(run_config_path)
                except prc.ProjectRunConfigError:
                    loaded_cfg = None

            if loaded_cfg is not None:
                sync_runs_dir = Path(str(loaded_cfg.isolation_paths["sync_runs_dir"]))
                found = queue_execution.inspect_durable_sync_run(
                    sync_runs_dir,
                    run_id=run_id_file_val or active_run_id,
                    client_token=client_token,
                )
                if found is None:
                    self.store.release_attempt_budget(attempt_id, reason="interrupted_before_run_persisted")
                    self.store.reconcile_interrupted_attempt(
                        attempt_id,
                        reset_to_pending=True,
                        attempt_status=AttemptStatus.INTERRUPTED,
                        error_code="WORKER_INTERRUPTED_BEFORE_RUN_PERSISTED",
                        error_message=(
                            f"Child process (pid={child_pid}) exited without result.json and no durable Sync run "
                            "exists for this item; safe to reset to pending."
                        ),
                    )
                    return

                from execution import queue_policy

                found_run_id = str(found["run_id"])
                snap = dict(found["snapshot"] or {})
                self.store.bind_item_active_run_id(item_id, found_run_id, stage_name="translate")
                progress = snap.get("progress") if isinstance(snap.get("progress"), Mapping) else {}
                reqs = progress.get("requests") if isinstance(progress.get("requests"), Mapping) else {}
                outcome_unknown_reqs = int(reqs.get("outcome_unknown") or 0)
                in_flight_reqs = int(reqs.get("in_flight") or 0)
                run_status = str(snap.get("run_status") or "").strip().lower()
                valid_tx = queue_execution.extract_valid_translations_summary(snap)
                recovered_payload = {
                    "schema_version": queue_execution.QUEUE_EXECUTION_SCHEMA_VERSION,
                    "run_id": found_run_id,
                    "run_status": run_status,
                    "client_token": client_token,
                    "action": "recovered_from_durable_store",
                    "progress": dict(progress),
                    "valid_translations": valid_tx,
                    "writeback_executed": False,
                }
                if outcome_unknown_reqs > 0 or in_flight_reqs > 0:
                    err_code_rec = QueueErrorCode.QUEUE_ATTEMPT_OUTCOME_UNKNOWN.value
                    err_msg_rec = (
                        f"Recovered durable Sync run '{found_run_id}' with outcome_unknown={outcome_unknown_reqs}, "
                        f"in_flight={in_flight_reqs}; blocking to prevent duplicate billing."
                    )
                    self.store.settle_attempt_budget(
                        job_id,
                        item_id,
                        stage_name,
                        attempt_id,
                        queue_policy.extract_attempt_cost_records(
                            stage_name,
                            attempt_id,
                            recovered_payload,
                            attempt_status=AttemptStatus.OUTCOME_UNKNOWN,
                            error_code=err_code_rec,
                            error_message=err_msg_rec,
                            log_path=str(attempt.get("log_path") or ""),
                            child_pid=int(child_pid) if child_pid is not None else None,
                        ),
                    )
                    self.store.reconcile_interrupted_attempt(
                        attempt_id,
                        reset_to_pending=False,
                        attempt_status=AttemptStatus.OUTCOME_UNKNOWN,
                        error_code=err_code_rec,
                        error_message=err_msg_rec,
                        result=recovered_payload,
                    )
                elif run_status == "completed":
                    recovered_payload["status"] = "completed"
                    self.store.settle_attempt_budget(
                        job_id,
                        item_id,
                        stage_name,
                        attempt_id,
                        queue_policy.extract_attempt_cost_records(
                            stage_name,
                            attempt_id,
                            recovered_payload,
                            attempt_status=AttemptStatus.SUCCEEDED,
                            log_path=str(attempt.get("log_path") or ""),
                            child_pid=int(child_pid) if child_pid is not None else None,
                        ),
                    )
                    self.store.complete_attempt(
                        attempt_id,
                        status=AttemptStatus.SUCCEEDED,
                        run_id=found_run_id,
                        result=recovered_payload,
                    )
                elif run_status == "completed_with_errors":
                    recovered_payload["status"] = "partial_failure"
                    self.store.settle_attempt_budget(
                        job_id,
                        item_id,
                        stage_name,
                        attempt_id,
                        queue_policy.extract_attempt_cost_records(
                            stage_name,
                            attempt_id,
                            recovered_payload,
                            attempt_status=AttemptStatus.FAILED,
                            error_code=queue_execution.QUEUE_TRANSLATE_PARTIAL_FAILURE,
                            error_message=f"Recovered partially failed durable Sync run '{found_run_id}'.",
                            log_path=str(attempt.get("log_path") or ""),
                            child_pid=int(child_pid) if child_pid is not None else None,
                        ),
                    )
                    self.store.complete_attempt(
                        attempt_id,
                        status=AttemptStatus.FAILED,
                        run_id=found_run_id,
                        error_code=queue_execution.QUEUE_TRANSLATE_PARTIAL_FAILURE,
                        error_message=f"Recovered partially failed durable Sync run '{found_run_id}'.",
                        result=recovered_payload,
                    )
                elif run_status in {"planned", "running"}:
                    self.store.settle_attempt_budget(
                        job_id,
                        item_id,
                        stage_name,
                        attempt_id,
                        queue_policy.extract_attempt_cost_records(
                            stage_name,
                            attempt_id,
                            recovered_payload,
                            attempt_status=AttemptStatus.INTERRUPTED,
                            log_path=str(attempt.get("log_path") or ""),
                            child_pid=int(child_pid) if child_pid is not None else None,
                        ),
                    )
                    self.store.reconcile_interrupted_attempt(
                        attempt_id,
                        reset_to_pending=True,
                        attempt_status=AttemptStatus.INTERRUPTED,
                        error_code="WORKER_INTERRUPTED_RESUMABLE_RUN",
                        error_message=(
                            f"Recovered clean resumable durable Sync run '{found_run_id}'; "
                            "reset to pending so next attempt resumes via sync-resume."
                        ),
                        result=recovered_payload,
                    )
                else:
                    recovered_payload["status"] = "failed"
                    self.store.settle_attempt_budget(
                        job_id,
                        item_id,
                        stage_name,
                        attempt_id,
                        queue_policy.extract_attempt_cost_records(
                            stage_name,
                            attempt_id,
                            recovered_payload,
                            attempt_status=AttemptStatus.FAILED,
                            error_code=queue_execution.QUEUE_TRANSLATE_RUN_FAILED,
                            error_message=f"Recovered failed durable Sync run '{found_run_id}' (status={run_status}).",
                            log_path=str(attempt.get("log_path") or ""),
                            child_pid=int(child_pid) if child_pid is not None else None,
                        ),
                    )
                    self.store.complete_attempt(
                        attempt_id,
                        status=AttemptStatus.FAILED,
                        run_id=found_run_id,
                        error_code=queue_execution.QUEUE_TRANSLATE_RUN_FAILED,
                        error_message=f"Recovered failed durable Sync run '{found_run_id}' (status={run_status}).",
                        result=recovered_payload,
                    )
                return

            from execution import queue_policy

            unk_err = (
                f"Child process (pid={child_pid}) exited without result.json during 'translate'; "
                "blocking item to prevent blind re-dispatch."
            )
            self.store.settle_attempt_budget(
                str(attempt["job_id"]),
                str(attempt["item_id"]),
                stage_name,
                attempt_id,
                queue_policy.extract_attempt_cost_records(
                    stage_name,
                    attempt_id,
                    None,
                    attempt_status=AttemptStatus.OUTCOME_UNKNOWN,
                    error_code=QueueErrorCode.QUEUE_ATTEMPT_OUTCOME_UNKNOWN.value,
                    error_message=unk_err,
                    log_path=str(attempt.get("log_path") or ""),
                    child_pid=int(child_pid) if child_pid is not None else None,
                ),
            )
            self.store.reconcile_interrupted_attempt(
                attempt_id,
                reset_to_pending=False,
                attempt_status=AttemptStatus.OUTCOME_UNKNOWN,
                error_code=QueueErrorCode.QUEUE_ATTEMPT_OUTCOME_UNKNOWN.value,
                error_message=unk_err,
            )
        else:
            self.store.release_attempt_budget(attempt_id, reason="worker_interrupted_non_billing")
            self.store.reconcile_interrupted_attempt(
                attempt_id,
                reset_to_pending=True,
                attempt_status=AttemptStatus.INTERRUPTED,
                error_code="WORKER_INTERRUPTED_RECOVERED",
                error_message=f"Recovered interrupted non-billing stage '{stage_name}' (pid={child_pid}); reset to pending.",
            )

    def recover_inflight(self, job_id: str) -> int:
        """Recover any in-flight attempts left behind by an interrupted worker."""
        inflight = self.store.list_inflight_attempts(job_id)
        for attempt in inflight:
            self._recover_attempt(attempt)
        return len(inflight)

    def run_job(self, job_id: str) -> dict[str, Any]:
        """Acquire exclusive lock + lease, recover in-flight work, and run serially."""
        try:
            lock_ctx = atomic_io.exclusive_file_lock(str(self.lock_path), timeout=0.0)
            lock_ctx.__enter__()
        except atomic_io.AtomicFileLockTimeoutError as exc:
            raise QueueError(
                QueueErrorCode.QUEUE_WORKER_BUSY,
                "Another queue worker already holds worker.lock.",
                details={"lock_path": str(self.lock_path), "job_id": job_id},
            ) from exc

        lease_acquired = False
        try:
            self.store.acquire_worker_lease(
                self.worker_id,
                os.getpid(),
                worker_create_time=get_process_create_time(os.getpid()),
                job_id=job_id,
                ttl_seconds=self.lease_ttl_seconds,
                pid_alive_fn=self.pid_alive_fn,
            )
            lease_acquired = True

            snapshot = self.store.get_job_snapshot(job_id)
            if JobStatus(snapshot["status"]) in TERMINAL_JOB_STATUSES:
                return snapshot

            self.recover_inflight(job_id)
            snapshot = self.store.get_job_snapshot(job_id)
            if JobStatus(snapshot["status"]) in TERMINAL_JOB_STATUSES:
                return snapshot
            if snapshot["status"] in {JobStatus.PAUSED.value, JobStatus.PAUSE_REQUESTED.value}:
                return self.store.request_pause(job_id) if snapshot["status"] == JobStatus.PAUSE_REQUESTED.value else snapshot
            if snapshot["status"] == JobStatus.STOP_REQUESTED.value:
                return self.store.request_stop(job_id)

            from execution import queue_policy

            self.store.mark_job_running(job_id)
            while True:
                self.store.renew_worker_lease(
                    self.worker_id,
                    job_id=job_id,
                    ttl_seconds=self.lease_ttl_seconds,
                )
                # Pre-dispatch budget gate: peek next pending stage before claiming.
                peek = self.store.peek_next_stage(job_id)
                stage_estimate: dict[str, Any] = {}
                if peek is not None:
                    preview_claim, item_snap = peek
                    job_opts = preview_claim.get("options") if isinstance(preview_claim.get("options"), Mapping) else {}
                    if self.budget_estimator is not None:
                        stage_estimate = dict(self.budget_estimator(preview_claim, item_snap) or {})
                    else:
                        stage_estimate = queue_policy.estimate_stage_dispatch(
                            preview_claim,
                            item_snap,
                            job_options=job_opts,
                        )
                    ledger_summary = self.store.get_job_budget_summary(job_id)
                    if (
                        ledger_summary.get("budget_usd") is not None
                        and preview_claim["stage_name"] == "translate"
                        and self.budget_estimator is None
                        and isinstance(self.stage_runner, SubprocessStageRunner)
                    ):
                        stage_estimate = _offline_translation_estimate(item_snap, job_opts)
                    decision = queue_policy.evaluate_dispatch_budget(
                        budget_usd=ledger_summary.get("budget_usd"),
                        ledger_summary=ledger_summary,
                        stage_estimate=stage_estimate,
                    )
                    if not decision.allow:
                        current = self.store.peek_next_stage(job_id)
                        if current is None or current[0]["item_id"] != preview_claim["item_id"]:
                            continue
                        self.store.request_pause(
                            job_id,
                            reason=decision.pause_reason,
                            pause_code=decision.pause_code,
                        )
                        break

                claim = self.store.claim_next_stage(
                    job_id, self.worker_id, expected_item_id=preview_claim["item_id"] if peek else "",
                )
                if claim is None:
                    if peek and self.store.peek_next_stage(job_id) is not None:
                        continue
                    break

                if peek and ledger_summary.get("budget_usd") is not None:
                    claim["remaining_usd"] = decision.remaining_budget_usd

                # Reserve in-flight budget before launching any billable stage.
                if stage_estimate.get("billable"):
                    cats = list(stage_estimate.get("categories") or ())
                    primary_cat = str(stage_estimate.get("category") or (cats[0] if cats else "translation"))
                    est_max = stage_estimate.get("estimated_max_usd")
                    reserve_val = float(est_max) if (stage_estimate.get("pricing_status") == "known" and est_max is not None and float(est_max) > 0) else 0.0
                    self.store.reserve_attempt_budget(
                        job_id,
                        str(claim["item_id"]),
                        str(claim["stage_name"]),
                        str(claim["attempt_id"]),
                        category=primary_cat,
                        estimated_min_usd=stage_estimate.get("estimated_min_usd"),
                        estimated_max_usd=est_max,
                        reserved_usd=reserve_val,
                        pricing_status=str(stage_estimate.get("pricing_status") or "unknown"),
                        currency=str(stage_estimate.get("currency") or "USD"),
                    )

                captured_log_path: list[str] = [""]
                captured_pid: list[int | None] = [None]

                def _on_spawn(
                    child_pid: int,
                    child_create_time: float | None,
                    argv: Sequence[str],
                    log_path: str,
                    _attempt_id: str = claim["attempt_id"],
                    _log_ref: list[str] = captured_log_path,
                    _pid_ref: list[int | None] = captured_pid,
                ) -> None:
                    _log_ref[0] = str(log_path or "")
                    _pid_ref[0] = int(child_pid) if child_pid is not None else None
                    self.store.mark_attempt_running(
                        _attempt_id,
                        child_pid=child_pid,
                        child_create_time=child_create_time,
                        command_argv=argv,
                        log_path=log_path,
                    )

                def _on_heartbeat() -> None:
                    self.store.renew_worker_lease(
                        self.worker_id,
                        job_id=job_id,
                        ttl_seconds=self.lease_ttl_seconds,
                    )

                try:
                    outcome = self.stage_runner.run(
                        claim,
                        on_spawn=_on_spawn,
                        on_heartbeat=_on_heartbeat,
                    )
                except Exception as exc:
                    outcome = StageExecutionResult(
                        status=AttemptStatus.FAILED,
                        error_code="STAGE_RUNNER_EXCEPTION",
                        error_message=str(exc),
                    )

                cost_records = queue_policy.extract_attempt_cost_records(
                    str(claim["stage_name"]),
                    str(claim["attempt_id"]),
                    outcome.result,
                    attempt_status=outcome.status,
                    error_code=outcome.error_code,
                    error_message=outcome.error_message,
                    log_path=captured_log_path[0],
                    child_pid=captured_pid[0],
                    stage_estimate=stage_estimate,
                )

                if outcome.status is AttemptStatus.SUCCEEDED:
                    self.store.settle_attempt_budget(
                        job_id,
                        str(claim["item_id"]),
                        str(claim["stage_name"]),
                        str(claim["attempt_id"]),
                        cost_records,
                    )
                    self.store.complete_attempt(
                        claim["attempt_id"],
                        status=outcome.status,
                        exit_code=outcome.exit_code,
                        run_id=outcome.run_id,
                        error_code=outcome.error_code,
                        error_message=outcome.error_message,
                        result=outcome.result,
                    )
                    continue

                retry_policy = queue_policy.QueueRetryPolicy.from_options(
                    claim.get("options") if isinstance(claim.get("options"), Mapping) else {}
                )
                classification = queue_policy.classify_stage_failure(
                    stage_name=str(claim["stage_name"]),
                    attempt_status=outcome.status,
                    error_code=outcome.error_code,
                    error_message=outcome.error_message,
                    result=outcome.result,
                    attempt_ordinal=int(claim.get("ordinal") or 1),
                    retry_policy=retry_policy,
                )
                if classification.disposition is queue_policy.RecoveryDisposition.SAFE_RETRY_BACKOFF:
                    self.store.reset_stage_for_safe_retry(
                        str(claim["attempt_id"]),
                        error_code=outcome.error_code,
                        error_message=classification.reason,
                        backoff_seconds=classification.backoff_seconds,
                    )
                    if classification.backoff_seconds > 0:
                        self.sleep_fn(classification.backoff_seconds)
                    continue

                if classification.disposition is queue_policy.RecoveryDisposition.PAUSE_ALL_BUDGET_OR_BALANCE:
                    dispatched = (
                        isinstance(outcome.result, Mapping)
                        and outcome.result.get("model_calls_dispatched") is True
                    )
                    if dispatched:
                        self.store.settle_attempt_budget(
                            job_id,
                            str(claim["item_id"]),
                            str(claim["stage_name"]),
                            str(claim["attempt_id"]),
                            cost_records,
                        )
                        self.store.complete_attempt(
                            claim["attempt_id"],
                            status=outcome.status,
                            exit_code=outcome.exit_code,
                            run_id=outcome.run_id,
                            error_code=outcome.error_code,
                            error_message=outcome.error_message,
                            result=outcome.result,
                        )
                    else:
                        self.store.reset_stage_for_safe_retry(
                            str(claim["attempt_id"]),
                            error_code=outcome.error_code,
                            error_message=classification.reason,
                            backoff_seconds=0.0,
                        )
                    self.store.request_pause(
                        job_id,
                        reason=classification.reason,
                        pause_code=classification.pause_code,
                    )
                    break

                # BLOCK_OUTCOME_UNKNOWN or ISOLATE_AND_CONTINUE: settle ledger & record item status.
                self.store.settle_attempt_budget(
                    job_id,
                    str(claim["item_id"]),
                    str(claim["stage_name"]),
                    str(claim["attempt_id"]),
                    cost_records,
                )
                effective_status = (
                    AttemptStatus.OUTCOME_UNKNOWN
                    if classification.disposition is queue_policy.RecoveryDisposition.BLOCK_OUTCOME_UNKNOWN
                    else outcome.status
                )
                self.store.complete_attempt(
                    claim["attempt_id"],
                    status=effective_status,
                    exit_code=outcome.exit_code,
                    run_id=outcome.run_id,
                    error_code=outcome.error_code,
                    error_message=outcome.error_message,
                    result=outcome.result,
                )
            return self.store.get_job_snapshot(job_id)
        finally:
            if lease_acquired:
                try:
                    self.store.release_worker_lease(self.worker_id)
                except Exception:
                    pass
            try:
                lock_ctx.__exit__(None, None, None)
            except Exception:
                pass


def start_background_worker(
    db_path: Path | str,
    job_id: str,
    *,
    python_exe: str | None = None,
) -> dict[str, Any]:
    """Spawn a detached background worker process that survives parent/GUI exit."""
    resolved_db = Path(db_path).resolve()
    resolved_db.parent.mkdir(parents=True, exist_ok=True)
    log_path = resolved_db.parent / "worker.log"
    exe = python_exe or sys.executable
    argv = [
        str(exe),
        "-m",
        "execution.queue_worker",
        "--queue-db",
        str(resolved_db),
        "--job-id",
        str(job_id),
    ]
    kwargs: dict[str, Any] = {
        "cwd": str(_tool_root()),
        "env": _sanitized_child_env(),
        "stdin": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        detached_process = 0x00000008
        create_new_process_group = 0x00000200
        create_no_window = 0x08000000
        kwargs["creationflags"] = detached_process | create_new_process_group | create_no_window
    else:
        kwargs["start_new_session"] = True

    with log_path.open("ab") as log_handle:
        kwargs["stdout"] = log_handle
        kwargs["stderr"] = subprocess.STDOUT
        proc = subprocess.Popen(argv, **kwargs)
    return {
        "worker_pid": int(proc.pid),
        "worker_log": str(log_path),
        "job_id": str(job_id),
        "queue_db": str(resolved_db),
    }


class QueueService:
    """Shared queue lifecycle API consumed by CLI commands and future GUI (#721)."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path).resolve() if db_path else default_queue_db_path()
        self.store = QueueStore(self.db_path)

    def create_job(
        self,
        *,
        mode: QueueMode | str,
        project_ids: Sequence[str] = (),
        workspace: Path | str | None = None,
        project_roots: Sequence[str | Path] = (),
        run_config_paths: Sequence[str | Path] = (),
        bound_run_id: str = "",
        bound_run_ids: Sequence[str] = (),
        isolation_root: Path | str | None = None,
        base_config_path: Path | str | None = None,
        api_keys_file: Path | str | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resolve targets through P1 ``ProjectRunConfig`` and persist a queue job."""
        resolved_mode = normalize_mode(mode)
        raw_count = len(project_ids) + len(project_roots) + len(run_config_paths)
        if raw_count == 0:
            raise QueueError(
                QueueErrorCode.QUEUE_INVALID_ARGUMENT,
                "Provide at least one target via --project-id, --project-root, or --run-config.",
            )
        explicit_bound_list = [str(r or "").strip() for r in bound_run_ids]
        if not explicit_bound_list and str(bound_run_id or "").strip():
            explicit_bound_list = [str(bound_run_id).strip()]
        if explicit_bound_list and len(explicit_bound_list) not in {1, raw_count}:
            raise QueueError(
                QueueErrorCode.QUEUE_INVALID_ARGUMENT,
                f"--bound-run-id count ({len(explicit_bound_list)}) must be 1 or match target count ({raw_count}).",
            )
        if len(explicit_bound_list) == 1 and raw_count > 1:
            raise QueueError(
                QueueErrorCode.QUEUE_INVALID_ARGUMENT,
                "A single --bound-run-id cannot be shared across multiple projects.",
            )
        if resolved_mode is QueueMode.CHECK_ONLY:
            if not explicit_bound_list or len(explicit_bound_list) != raw_count:
                raise QueueError(
                    QueueErrorCode.QUEUE_CHECK_RUN_ID_REQUIRED,
                    "Queue mode 'check_only' requires one explicit --bound-run-id per project.",
                )
            for rid in explicit_bound_list:
                if not rid or rid.lower() in {"latest", "--latest"}:
                    raise QueueError(
                        QueueErrorCode.QUEUE_CHECK_RUN_ID_REQUIRED,
                        f"Queue mode 'check_only' forbids empty or implicit '{rid}' run selection.",
                    )

        def _item_bound_run_id(idx: int) -> str:
            if not explicit_bound_list:
                return ""
            return explicit_bound_list[idx]

        run_cfg_dir = self.db_path.parent / "run_configs"
        items: list[dict[str, Any]] = []
        try:
            for rc_path in run_config_paths:
                cfg = prc.load_project_run_config(rc_path)
                prc.verify_project_run_config(cfg)
                saved = prc.canonical_abs_path(rc_path)
                items.append(
                    {
                        "project_id": cfg.project.get("id", ""),
                        "project_key": cfg.project["project_key"],
                        "project_name": cfg.project.get("name", ""),
                        "project_root": cfg.project["project_root"],
                        "run_config_path": saved,
                        "bound_run_id": _item_bound_run_id(len(items)),
                    }
                )
            for pid in project_ids:
                cfg = prc.resolve_project_run_config(
                    project_id=pid,
                    workspace=workspace,
                    isolation_root=isolation_root,
                    base_config_path=base_config_path,
                    api_keys_file=api_keys_file,
                )
                saved = str(
                    prc.write_project_run_config(
                        cfg,
                        run_cfg_dir / f"{cfg.project['project_key']}-{uuid.uuid4().hex[:8]}.json",
                    )
                )
                items.append(
                    {
                        "project_id": cfg.project.get("id", ""),
                        "project_key": cfg.project["project_key"],
                        "project_name": cfg.project.get("name", ""),
                        "project_root": cfg.project["project_root"],
                        "run_config_path": saved,
                        "bound_run_id": _item_bound_run_id(len(items)),
                    }
                )
            for proot in project_roots:
                cfg = prc.resolve_project_run_config(
                    project_root=proot,
                    isolation_root=isolation_root,
                    base_config_path=base_config_path,
                    api_keys_file=api_keys_file,
                )
                saved = str(
                    prc.write_project_run_config(
                        cfg,
                        run_cfg_dir / f"{cfg.project['project_key']}-{uuid.uuid4().hex[:8]}.json",
                    )
                )
                items.append(
                    {
                        "project_id": cfg.project.get("id", ""),
                        "project_key": cfg.project["project_key"],
                        "project_name": cfg.project.get("name", ""),
                        "project_root": cfg.project["project_root"],
                        "run_config_path": saved,
                        "bound_run_id": _item_bound_run_id(len(items)),
                    }
                )
        except prc.ProjectRunConfigError as exc:
            raise QueueError(
                QueueErrorCode.QUEUE_INVALID_ARGUMENT,
                str(exc),
                semantic_exit_code=exc.semantic_exit_code,
                details={"source_code": exc.code, **exc.details},
            ) from exc

        return self.store.create_job(resolved_mode, items, options=options)

    def start_job(
        self,
        job_id: str,
        *,
        foreground: bool = False,
        stage_runner: StageRunner | None = None,
    ) -> dict[str, Any]:
        """Start (or resume) a queue job in-process or via detached background worker."""
        snapshot = self.store.get_job_snapshot(job_id)
        if JobStatus(snapshot["status"]) in TERMINAL_JOB_STATUSES:
            raise QueueError(
                QueueErrorCode.QUEUE_INVALID_TRANSITION,
                f"Cannot start terminal queue job '{job_id}' in status '{snapshot['status']}'.",
                details={"job_id": job_id, "status": snapshot["status"]},
            )
        if snapshot["status"] in {JobStatus.PAUSED.value, JobStatus.PAUSE_REQUESTED.value}:
            self.store.request_resume(job_id)
        if foreground:
            worker = QueueWorker(self.store, stage_runner=stage_runner)
            return worker.run_job(job_id)
        lease = self.store.get_worker_lease()
        if lease and is_process_alive(int(lease["worker_pid"]), lease.get("worker_create_time")):
            raise QueueError(
                QueueErrorCode.QUEUE_WORKER_BUSY,
                f"Another queue worker (pid={lease['worker_pid']}) is already active.",
                details={
                    "holder_worker_id": str(lease["worker_id"]),
                    "holder_pid": int(lease["worker_pid"]),
                    "holder_job_id": str(lease["job_id"] or ""),
                },
            )
        spawn = start_background_worker(self.db_path, job_id)
        return {
            **self.store.get_job_snapshot(job_id),
            "background_worker": spawn,
        }

    def status(self, job_id: str | None = None, *, limit: int = 20) -> dict[str, Any]:
        """Return one job snapshot, or the list of recent jobs when *job_id* is omitted."""
        from execution.queue_view_model import allowed_job_actions, summarize_job_overview

        if job_id:
            snapshot = self.store.get_job_snapshot(job_id)
            overview = summarize_job_overview(snapshot)
            snapshot["allowed_actions"] = overview["allowed_actions"]
            snapshot["overview"] = overview
            snapshot["has_writeback_action"] = False
            return snapshot
        jobs = self.store.list_jobs(limit=limit)
        for job in jobs:
            job["allowed_actions"] = allowed_job_actions(job)
            job["has_writeback_action"] = False
        return {
            "queue_db": str(self.db_path),
            "worker_lease": self.store.get_worker_lease(),
            "jobs": jobs,
            "has_writeback_action": False,
        }

    def pause_job(self, job_id: str, *, reason: str = "") -> dict[str, Any]:
        return self.store.request_pause(job_id, reason=reason)

    def resume_job(
        self,
        job_id: str,
        *,
        start: bool = False,
        foreground: bool = False,
    ) -> dict[str, Any]:
        snapshot = self.store.request_resume(job_id)
        if start:
            return self.start_job(job_id, foreground=foreground)
        return snapshot

    def stop_job(self, job_id: str, *, reason: str = "") -> dict[str, Any]:
        return self.store.request_stop(job_id, reason=reason)

    def reorder_job(self, job_id: str, item_ids: Sequence[str]) -> dict[str, Any]:
        return self.store.reorder_items(job_id, item_ids)

    def skip_item(self, job_id: str, item_id: str, *, reason: str = "") -> dict[str, Any]:
        return self.store.skip_item(job_id, item_id, reason=reason)

    def retry_item(
        self,
        job_id: str,
        item_id: str = "",
        *,
        ack_unknown_billing: bool = False,
    ) -> dict[str, Any]:
        if item_id:
            return self.store.retry_item(
                job_id,
                item_id,
                ack_unknown_billing=ack_unknown_billing,
            )
        return self.store.retry_failed_items(
            job_id,
            ack_unknown_billing=ack_unknown_billing,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detached background worker for Ren'Py queue jobs (#718).")
    parser.add_argument("--queue-db", required=True, help="Path to queue SQLite database.")
    parser.add_argument("--job-id", required=True, help="Queue job ID to execute.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    store = QueueStore(args.queue_db)
    worker = QueueWorker(store)
    try:
        worker.run_job(args.job_id)
    except QueueError as exc:
        if exc.code is QueueErrorCode.QUEUE_WORKER_BUSY:
            return cli_contract.EXIT_RETRYABLE
        return cli_contract.EXIT_BLOCKED
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
