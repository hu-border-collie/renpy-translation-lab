"""Tests for #718 background QueueWorker, double-start guard, detachment, and crash recovery."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from execution import project_run_config as prc
from execution.queue_contracts import (
    AttemptStatus,
    ItemStatus,
    JobStatus,
    QueueError,
    QueueErrorCode,
    QueueMode,
    StageStatus,
)
from execution.queue_store import QueueStore
from execution.queue_worker import (
    QueueWorker,
    StageExecutionResult,
    _read_proc_stat_state,
    attempt_artifact_paths,
    get_process_create_time,
    is_process_alive,
)
from foundation import cli_contract


def _seed_renpy_project(project_root: Path, *, text: str = "Hello world.") -> Path:
    orig_game = project_root / "original" / "game"
    orig_game.mkdir(parents=True, exist_ok=True)
    (orig_game / "options.rpy").write_text('define config.version = "1.0.0"\n', encoding="utf-8")
    (orig_game / "script.rpy").write_text(f'label start:\n    "{text}"\n', encoding="utf-8")
    work_game = project_root / "work" / "game"
    work_game.mkdir(parents=True, exist_ok=True)
    (work_game / "options.rpy").write_text('define config.version = "1.0.0"\n', encoding="utf-8")
    tl_dir = work_game / "tl" / "schinese"
    tl_dir.mkdir(parents=True, exist_ok=True)
    (tl_dir / "script.rpy").write_text(
        f'translate schinese start_0001:\n    # "{text}"\n    ""\n',
        encoding="utf-8",
    )
    return project_root


class _SlowFakeRunner:
    def __init__(self, delay: float = 0.25) -> None:
        self.delay = delay
        self.calls: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def run(self, claim, *, on_spawn, on_heartbeat):
        on_spawn(os.getpid(), get_process_create_time(os.getpid()), ["fake", claim["stage_name"]], "")
        with self._lock:
            self.calls.append((claim["project_id"], claim["stage_name"]))
        time.sleep(self.delay)
        on_heartbeat()
        return StageExecutionResult(status=AttemptStatus.SUCCEEDED, exit_code=0)


class QueueWorkerTests(unittest.TestCase):
    def test_double_start_threads_never_double_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = QueueStore(Path(tmp) / "queue.sqlite3")
            job = store.create_job(
                QueueMode.PREPARE_ONLY,
                [
                    {
                        "project_id": "p1",
                        "project_key": "p1-key",
                        "project_root": "/ws/P1",
                    },
                    {
                        "project_id": "p2",
                        "project_key": "p2-key",
                        "project_root": "/ws/P2",
                    },
                ],
            )
            runner = _SlowFakeRunner(delay=0.25)
            errors: list[QueueError] = []
            results: list[dict] = []

            def _run(name: str):
                w = QueueWorker(store, worker_id=name, stage_runner=runner)
                try:
                    results.append(w.run_job(job["job_id"]))
                except QueueError as exc:
                    errors.append(exc)

            t1 = threading.Thread(target=_run, args=("w1",))
            t2 = threading.Thread(target=_run, args=("w2",))
            t1.start()
            time.sleep(0.05)
            t2.start()
            t1.join(timeout=10)
            t2.join(timeout=10)

            self.assertEqual(len(results), 1)
            self.assertEqual(len(errors), 1)
            self.assertEqual(errors[0].code, QueueErrorCode.QUEUE_WORKER_BUSY)
            self.assertEqual(results[0]["status"], JobStatus.COMPLETED.value)
            self.assertEqual(len(runner.calls), 2)
            for item in results[0]["items"]:
                self.assertEqual(item["stages"][0]["attempt_count"], 1)

    def test_double_start_os_subprocesses_never_double_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "queue.sqlite3"
            store = QueueStore(db_path)
            proj_a = _seed_renpy_project(root / "Game_A", text="Alpha.")
            proj_b = _seed_renpy_project(root / "Game_B", text="Beta.")
            cfg_path = root / "global_translator_config.json"
            cfg_path.write_text(
                json.dumps({"engine": "renpy", "game_root": str(proj_a / "work")}),
                encoding="utf-8",
            )
            rc_b = prc.resolve_project_run_config(
                project_root=proj_b, isolation_root=root / "iso", base_config_path=cfg_path
            )
            rc_b_path = prc.write_project_run_config(rc_b, root / "rc_b.json")
            job = store.create_job(
                QueueMode.PREPARE_ONLY,
                [
                    {
                        "project_id": "game_b",
                        "project_key": rc_b.project["project_key"],
                        "project_root": rc_b.project["project_root"],
                        "run_config_path": str(rc_b_path),
                    }
                ],
            )

            p1 = subprocess.Popen(
                [sys.executable, "-m", "execution.queue_worker", "--queue-db", str(db_path), "--job-id", job["job_id"]],
                cwd=str(Path(__file__).resolve().parents[2]),
            )
            p2 = subprocess.Popen(
                [sys.executable, "-m", "execution.queue_worker", "--queue-db", str(db_path), "--job-id", job["job_id"]],
                cwd=str(Path(__file__).resolve().parents[2]),
            )
            rc1 = p1.wait(timeout=30)
            rc2 = p2.wait(timeout=30)
            self.assertIn(0, (rc1, rc2))
            self.assertTrue(rc1 == cli_contract.EXIT_RETRYABLE or rc2 == cli_contract.EXIT_RETRYABLE or (rc1 == 0 and rc2 == 0))

            final = store.get_job_snapshot(job["job_id"])
            self.assertEqual(final["status"], JobStatus.COMPLETED.value)
            self.assertEqual(final["items"][0]["stages"][0]["attempt_count"], 1)

    def test_background_worker_survives_parent_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "queue.sqlite3"
            store = QueueStore(db_path)
            proj_a = _seed_renpy_project(root / "Game_A", text="Alpha.")
            proj_b = _seed_renpy_project(root / "Game_B", text="Beta.")
            cfg_path = root / "translator_config.json"
            cfg_path.write_text(
                json.dumps({"engine": "renpy", "game_root": str(proj_a / "work")}),
                encoding="utf-8",
            )
            orig_bytes = cfg_path.read_bytes()
            rc_b = prc.resolve_project_run_config(
                project_root=proj_b, isolation_root=root / "iso", base_config_path=cfg_path
            )
            rc_b_path = prc.write_project_run_config(rc_b, root / "rc_b.json")
            job = store.create_job(
                QueueMode.PREPARE_ONLY,
                [
                    {
                        "project_id": "game_b",
                        "project_key": rc_b.project["project_key"],
                        "project_root": rc_b.project["project_root"],
                        "run_config_path": str(rc_b_path),
                    }
                ],
            )

            # Intermediate launcher process (simulates GUI) spawns detached worker and exits immediately.
            launcher_code = (
                "from execution.queue_worker import start_background_worker; "
                f"res = start_background_worker({str(db_path)!r}, {job['job_id']!r}); "
                "print(res['worker_pid'])"
            )
            launcher = subprocess.run(
                [sys.executable, "-c", launcher_code],
                cwd=str(Path(__file__).resolve().parents[2]),
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(launcher.returncode, 0, launcher.stderr)
            worker_pid = int(launcher.stdout.strip().splitlines()[-1])

            # Wait for detached background worker to finish, release lease, and exit (releasing worker.log on Windows).
            deadline = time.monotonic() + 30.0
            final = None
            while time.monotonic() < deadline:
                snap = store.get_job_snapshot(job["job_id"])
                lease = store.get_worker_lease()
                if snap["status"] == JobStatus.COMPLETED.value and lease is None and not is_process_alive(worker_pid):
                    final = snap
                    break
                time.sleep(0.2)
            self.assertIsNotNone(final, "Detached background worker did not complete job in time.")
            self.assertEqual(final["items"][0]["status"], ItemStatus.SUCCEEDED.value)
            self.assertEqual(cfg_path.read_bytes(), orig_bytes)

    def test_recovery_waits_for_live_child_and_adopts_result_without_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "queue.sqlite3"
            store = QueueStore(db_path)
            job = store.create_job(
                QueueMode.PREPARE_ONLY,
                [{"project_id": "p1", "project_key": "p1-key", "project_root": "/ws/P1"}],
            )
            store.mark_job_running(job["job_id"])
            claim = store.claim_next_stage(job["job_id"], "crashed-worker")
            attempt_dir, result_path, _ = attempt_artifact_paths(db_path, claim["attempt_id"])
            attempt_dir.mkdir(parents=True, exist_ok=True)

            # Spawn a real short-lived child that writes result.json after sleeping briefly.
            envelope = cli_contract.success_envelope(
                "doctor", status="ready", result={"note": "adopted"}
            )
            child_code = (
                "import time, pathlib; "
                "time.sleep(0.6); "
                f"pathlib.Path({str(result_path)!r}).write_text({json.dumps(envelope)!r}, encoding='utf-8')"
            )
            child = subprocess.Popen([sys.executable, "-c", child_code])
            store.mark_attempt_running(
                claim["attempt_id"],
                child_pid=child.pid,
                child_create_time=get_process_create_time(child.pid),
                command_argv=["python", "-c", "..."],
            )
            self.assertTrue(is_process_alive(child.pid))

            runner = _SlowFakeRunner(delay=0.05)
            worker = QueueWorker(store, worker_id="recovery-worker", stage_runner=runner, recovery_poll_interval=0.1)
            final = worker.run_job(job["job_id"])
            child.wait(timeout=5)

            self.assertEqual(final["status"], JobStatus.COMPLETED.value)
            # Recovery adopted child's result.json — runner MUST NOT have been called!
            self.assertEqual(runner.calls, [])
            self.assertEqual(final["items"][0]["stages"][0]["attempt_count"], 1)

    def test_recovery_handles_prespawn_and_dead_without_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "queue.sqlite3"
            store = QueueStore(db_path)

            # Case A: claimed (pre-spawn crash) resets cleanly and executes once.
            job_a = store.create_job(
                QueueMode.PREPARE_ONLY,
                [{"project_id": "p1", "project_key": "p1-key", "project_root": "/ws/P1"}],
            )
            store.mark_job_running(job_a["job_id"])
            claim_a = store.claim_next_stage(job_a["job_id"], "dead-w")
            self.assertIsNotNone(claim_a)
            runner_a = _SlowFakeRunner(delay=0.01)
            res_a = QueueWorker(store, worker_id="rec-a", stage_runner=runner_a).run_job(job_a["job_id"])
            self.assertEqual(res_a["status"], JobStatus.COMPLETED.value)
            self.assertEqual(runner_a.calls, [("p1", "prepare")])

            # Case B: dead translate child without result.json -> OUTCOME_UNKNOWN / BLOCKED (no blind re-billing!)
            job_b = store.create_job(
                QueueMode.TRANSLATE_ONLY,
                [{"project_id": "p2", "project_key": "p2-key", "project_root": "/ws/P2"}],
            )
            store.mark_job_running(job_b["job_id"])
            claim_b = store.claim_next_stage(job_b["job_id"], "dead-w")
            store.mark_attempt_running(claim_b["attempt_id"], child_pid=99999999, child_create_time=1.0)
            runner_b = _SlowFakeRunner(delay=0.01)
            res_b = QueueWorker(
                store,
                worker_id="rec-b",
                stage_runner=runner_b,
                pid_alive_fn=lambda _p, _c: False,
            ).run_job(job_b["job_id"])
            self.assertEqual(runner_b.calls, [])
            self.assertEqual(res_b["items"][0]["status"], ItemStatus.BLOCKED.value)
            self.assertEqual(
                res_b["items"][0]["error_code"],
                QueueErrorCode.QUEUE_ATTEMPT_OUTCOME_UNKNOWN.value,
            )
            self.assertEqual(
                res_b["items"][0]["stages"][0]["status"],
                StageStatus.BLOCKED.value,
            )
            self.assertEqual(
                res_b["items"][0]["stages"][0]["attempts"][0]["status"],
                AttemptStatus.OUTCOME_UNKNOWN.value,
            )

    def test_is_process_alive_treats_linux_zombie_proc_stat_as_dead(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            stat_path = proc_root / "1234" / "stat"
            stat_path.parent.mkdir(parents=True, exist_ok=True)

            stat_path.write_text("1234 (python 3 (worker)) S 1 1234 1234 0 -1 0\n", encoding="utf-8")
            self.assertEqual(_read_proc_stat_state(1234, proc_root=proc_root), "S")

            stat_path.write_text("1234 (python3) Z 1 1234 1234 0 -1 0\n", encoding="utf-8")
            self.assertEqual(_read_proc_stat_state(1234, proc_root=proc_root), "Z")

            stat_path.write_text("1234 (python3) X 1 1234 1234 0 -1 0\n", encoding="utf-8")
            self.assertEqual(_read_proc_stat_state(1234, proc_root=proc_root), "X")

            self.assertIsNone(_read_proc_stat_state(9999, proc_root=proc_root))

        with (
            mock.patch("execution.queue_worker.os.name", "posix"),
            mock.patch("execution.queue_worker.os.kill", return_value=None),
        ):
            for dead_state in ("Z", "X"):
                with mock.patch("execution.queue_worker._read_proc_stat_state", return_value=dead_state):
                    self.assertFalse(is_process_alive(1234))
            for live_state in ("S", None):
                with mock.patch("execution.queue_worker._read_proc_stat_state", return_value=live_state):
                    self.assertTrue(is_process_alive(1234))


if __name__ == "__main__":
    unittest.main()
