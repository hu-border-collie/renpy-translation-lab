"""Unit tests for #718 queue contracts and SQLite QueueStore (including 10-project lifecycle)."""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from execution.queue_contracts import (
    AttemptStatus,
    ItemStatus,
    JobStatus,
    QueueError,
    QueueErrorCode,
    QueueMode,
    StageStatus,
    stages_for_mode,
    validate_stages,
)
from execution.queue_store import QueueStore


def _sample_items(count: int) -> list[dict[str, str]]:
    return [
        {
            "project_id": f"proj_{i:02d}",
            "project_key": f"proj-{i:02d}-key",
            "project_name": f"Project {i:02d}",
            "project_root": f"/workspace/Game_{i:02d}",
            "run_config_path": f"/tmp/rc_{i:02d}.json",
        }
        for i in range(1, count + 1)
    ]


class QueueStoreTests(unittest.TestCase):
    def test_contracts_reject_forbidden_writeback_stages_and_secrets(self):
        self.assertEqual(stages_for_mode(QueueMode.PREPARE_ONLY), ("prepare",))
        self.assertEqual(stages_for_mode(QueueMode.TRANSLATE_ONLY), ("translate", "check"))
        self.assertEqual(
            stages_for_mode(QueueMode.PREPARE_AND_TRANSLATE),
            ("prepare", "translate", "check"),
        )
        self.assertEqual(stages_for_mode(QueueMode.CHECK_ONLY), ("check",))

        for bad in ("apply", "apply_revisions", "work_apply", "work_preview", "sync_revisions", "repair"):
            with self.subTest(stage=bad):
                with self.assertRaises(QueueError) as ctx:
                    validate_stages([bad])
                self.assertEqual(ctx.exception.code, QueueErrorCode.QUEUE_WRITEBACK_FORBIDDEN)

        with tempfile.TemporaryDirectory() as tmp:
            store = QueueStore(Path(tmp) / "queue.sqlite3")
            with self.assertRaises(QueueError) as ctx:
                store.create_job(
                    QueueMode.PREPARE_ONLY,
                    _sample_items(1),
                    options={"api_key": "sk-secret"},
                )
            self.assertEqual(ctx.exception.code, QueueErrorCode.QUEUE_INVALID_ARGUMENT)

            with self.assertRaises(QueueError) as ctx:
                store.create_job(
                    QueueMode.PREPARE_ONLY,
                    _sample_items(1),
                    stages_override=["apply"],
                )
            self.assertEqual(ctx.exception.code, QueueErrorCode.QUEUE_WRITEBACK_FORBIDDEN)

            dup = _sample_items(1)
            with self.assertRaises(QueueError) as ctx:
                store.create_job(QueueMode.PREPARE_ONLY, [dup[0], dict(dup[0])])
            self.assertEqual(ctx.exception.code, QueueErrorCode.QUEUE_INVALID_ARGUMENT)

    def test_newer_schema_version_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "queue.sqlite3"
            QueueStore(db_path)
            conn = sqlite3.connect(str(db_path))
            try:
                conn.execute("UPDATE schema_meta SET version = 999")
                conn.commit()
            finally:
                conn.close()
            with self.assertRaises(QueueError) as ctx:
                QueueStore(db_path)
            self.assertEqual(ctx.exception.code, QueueErrorCode.QUEUE_SCHEMA_UNSUPPORTED)

    def test_ten_project_lifecycle_reorder_pause_resume_skip_retry_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = QueueStore(Path(tmp) / "queue.sqlite3")
            job = store.create_job(QueueMode.PREPARE_AND_TRANSLATE, _sample_items(10))
            job_id = job["job_id"]
            items = job["items"]
            self.assertEqual(len(items), 10)
            self.assertEqual(job["status"], JobStatus.PENDING.value)

            # 1) Reorder proj_02 ahead of proj_01 before starting
            reordered = store.reorder_items(job_id, [items[1]["item_id"], items[0]["item_id"]])
            self.assertEqual(reordered["items"][0]["project_id"], "proj_02")
            self.assertEqual(reordered["items"][1]["project_id"], "proj_01")

            # 2) Start and run proj_02 prepare -> succeeds; pause during translate
            store.mark_job_running(job_id)
            c1 = store.claim_next_stage(job_id, "w1")
            self.assertIsNotNone(c1)
            self.assertEqual((c1["project_id"], c1["stage_name"]), ("proj_02", "prepare"))
            # Serial invariant: second claim while in-flight returns None
            self.assertIsNone(store.claim_next_stage(job_id, "w2"))
            store.complete_attempt(c1["attempt_id"], status=AttemptStatus.SUCCEEDED, exit_code=0)

            c2 = store.claim_next_stage(job_id, "w1")
            self.assertEqual((c2["project_id"], c2["stage_name"]), ("proj_02", "translate"))
            paused_req = store.request_pause(job_id, reason="user_pause")
            self.assertEqual(paused_req["status"], JobStatus.PAUSE_REQUESTED.value)
            # Finishing active attempt cleanly transitions to PAUSED
            after_pause = store.complete_attempt(
                c2["attempt_id"], status=AttemptStatus.SUCCEEDED, exit_code=0, run_id="run-proj02"
            )
            self.assertEqual(after_pause["status"], JobStatus.PAUSED.value)
            self.assertIsNone(store.claim_next_stage(job_id, "w1"))

            # 3) Resume -> must go directly to proj_02 'check' (never re-run prepare/translate!)
            store.request_resume(job_id)
            store.mark_job_running(job_id)
            c3 = store.claim_next_stage(job_id, "w1")
            self.assertEqual((c3["project_id"], c3["stage_name"]), ("proj_02", "check"))
            self.assertEqual(c3["active_run_id"], "run-proj02")
            snap = store.complete_attempt(c3["attempt_id"], status=AttemptStatus.SUCCEEDED, exit_code=0)
            proj02 = next(i for i in snap["items"] if i["project_id"] == "proj_02")
            self.assertEqual(proj02["status"], ItemStatus.SUCCEEDED.value)
            self.assertEqual([s["attempt_count"] for s in proj02["stages"]], [1, 1, 1])

            # 4) Run proj_01: prepare succeeds, translate fails -> isolated!
            c = store.claim_next_stage(job_id, "w1")
            self.assertEqual((c["project_id"], c["stage_name"]), ("proj_01", "prepare"))
            store.complete_attempt(c["attempt_id"], status=AttemptStatus.SUCCEEDED, exit_code=0)
            c = store.claim_next_stage(job_id, "w1")
            self.assertEqual((c["project_id"], c["stage_name"]), ("proj_01", "translate"))
            store.complete_attempt(
                c["attempt_id"],
                status=AttemptStatus.FAILED,
                exit_code=1,
                error_code="SYNC_FAIL",
                error_message="boom",
            )

            # 5) Skip proj_03 (pending) and verify queue advances to proj_04
            proj03_id = next(i["item_id"] for i in store.get_job_snapshot(job_id)["items"] if i["project_id"] == "proj_03")
            store.skip_item(job_id, proj03_id, reason="not_needed")

            c = store.claim_next_stage(job_id, "w1")
            self.assertEqual((c["project_id"], c["stage_name"]), ("proj_04", "prepare"))
            store.complete_attempt(c["attempt_id"], status=AttemptStatus.SUCCEEDED, exit_code=0)

            # 6) Retry failed proj_01 -> ONLY translate & check reset; prepare stays SUCCEEDED (attempt_count=1)
            proj01_id = next(i["item_id"] for i in store.get_job_snapshot(job_id)["items"] if i["project_id"] == "proj_01")
            retried = store.retry_item(job_id, proj01_id)
            proj01 = next(i for i in retried["items"] if i["project_id"] == "proj_01")
            stage_map = {s["stage_name"]: s for s in proj01["stages"]}
            self.assertEqual(stage_map["prepare"]["status"], StageStatus.SUCCEEDED.value)
            self.assertEqual(stage_map["prepare"]["attempt_count"], 1)
            self.assertEqual(stage_map["translate"]["status"], StageStatus.PENDING.value)
            self.assertEqual(stage_map["check"]["status"], StageStatus.PENDING.value)

            c = store.claim_next_stage(job_id, "w1")
            self.assertEqual((c["project_id"], c["stage_name"]), ("proj_01", "translate"))
            self.assertEqual(c["ordinal"], 2)
            store.complete_attempt(c["attempt_id"], status=AttemptStatus.SUCCEEDED, exit_code=0, run_id="run-proj01")
            c = store.claim_next_stage(job_id, "w1")
            self.assertEqual((c["project_id"], c["stage_name"]), ("proj_01", "check"))
            store.complete_attempt(c["attempt_id"], status=AttemptStatus.SUCCEEDED, exit_code=0)

            # 7) Request stop mid-attempt on proj_04 translate -> transitions to STOPPED, no further dispatch
            c = store.claim_next_stage(job_id, "w1")
            self.assertEqual((c["project_id"], c["stage_name"]), ("proj_04", "translate"))
            stop_req = store.request_stop(job_id, reason="user_stop")
            self.assertEqual(stop_req["status"], JobStatus.STOP_REQUESTED.value)
            stopped = store.complete_attempt(c["attempt_id"], status=AttemptStatus.SUCCEEDED, exit_code=0)
            self.assertEqual(stopped["status"], JobStatus.STOPPED.value)
            self.assertIsNone(store.claim_next_stage(job_id, "w1"))

            # Verify proj_05..proj_10 were marked stopped and resume is refused
            for pid in (f"proj_{n:02d}" for n in range(5, 11)):
                item = next(i for i in stopped["items"] if i["project_id"] == pid)
                self.assertEqual(item["status"], ItemStatus.STOPPED.value)
            with self.assertRaises(QueueError) as ctx:
                store.request_resume(job_id)
            self.assertEqual(ctx.exception.code, QueueErrorCode.QUEUE_INVALID_TRANSITION)

            # Verify completed proj_01 / proj_02 never re-ran prepare
            final_p1 = next(i for i in stopped["items"] if i["project_id"] == "proj_01")
            final_p2 = next(i for i in stopped["items"] if i["project_id"] == "proj_02")
            self.assertEqual([s["attempt_count"] for s in final_p1["stages"]], [1, 2, 1])
            self.assertEqual([s["attempt_count"] for s in final_p2["stages"]], [1, 1, 1])

    def test_worker_lease_blocks_live_other_and_recovers_dead(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = QueueStore(Path(tmp) / "queue.sqlite3")
            store.acquire_worker_lease(
                "worker-a", 12345, job_id="job-1", ttl_seconds=60.0, pid_alive_fn=lambda _p, _c: True
            )
            with self.assertRaises(QueueError) as ctx:
                store.acquire_worker_lease(
                    "worker-b", 67890, job_id="job-1", ttl_seconds=60.0, pid_alive_fn=lambda _p, _c: True
                )
            self.assertEqual(ctx.exception.code, QueueErrorCode.QUEUE_WORKER_BUSY)

            # Dead previous holder allows atomic takeover
            lease = store.acquire_worker_lease(
                "worker-b", 67890, job_id="job-1", ttl_seconds=60.0, pid_alive_fn=lambda _p, _c: False
            )
            self.assertEqual(lease["worker_id"], "worker-b")
            store.release_worker_lease("worker-b")
            self.assertIsNone(store.get_worker_lease())


if __name__ == "__main__":
    unittest.main()
