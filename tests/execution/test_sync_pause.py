"""Direct MV dispatch control with synthetic requests and offline providers."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from execution.durable_sync_executor import ProviderFailure, ProviderOutcome
from execution.sync_run_contracts import ErrorCategory, SyncRunError, build_run_id
from execution.sync_run_service import SyncRunService
from execution.sync_run_store import SyncRunStore
from tests.execution.test_durable_sync_executor import (
    ConcurrentBlockingBackend, ScriptedBackend, make_plan, make_request, simple_child_builder,
)


class PauseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.backend = ScriptedBackend()
        self.service = SyncRunService(
            self.root, backend_factory=lambda _: self.backend,
            derived_builder_factory=lambda _: simple_child_builder,
        )

    def create(self, concurrency=1, engine="rpgmaker_mv", token=None):
        plan = make_plan()
        plan["source_identity"]["engine"] = engine
        self.run = build_run_id(token)
        self.store, _ = SyncRunStore.bootstrap(
            self.root, self.run, plan=plan, client_token=token,
            requests=[make_request(f"req-{i}", [f"item-{i}"]) for i in range(6)],
            executor_policy={"max_in_flight": concurrency},
        )
        return self.run

    def drain(self, concurrency, **options):
        self.backend = ConcurrentBlockingBackend(concurrency)
        with ThreadPoolExecutor(1) as worker:
            future = worker.submit(self.service.resume, self.run, **options)
            try:
                self.assertTrue(self.backend.started_event.wait(5))
                self.assertEqual(self.service.pause(self.run)["run_status"], "pause_requested")
                self.assertFalse(self.service.pause(self.run)["changed"])
                with self.assertRaises(SyncRunError):
                    self.service.resume(self.run)
            finally:
                self.backend.release.set()
            paused = future.result(timeout=5)
        self.assertEqual(self.backend.max_active, concurrency)
        self.assertEqual(len(self.backend.started), concurrency)
        self.assertFalse(self.backend.cancelled)
        self.assertEqual(paused["run_status"], "paused")
        self.assertEqual(paused["progress"]["attempts"]["late_ignored"], 0)
        with self.store._conn() as conn:
            self.assertIsNone(conn.execute("SELECT * FROM leases").fetchone())
        return paused

    def test_reconfigure_twice_and_resume_in_new_process(self):
        self.create(token="direct")
        frozen = self.store.get_run()["policy_json"]
        one = self.drain(1)
        generation = one["dispatch_control"]["generation"]
        two = self.drain(2, paused_limits={"max_in_flight": 2, "max_elapsed_seconds": 7200,
                                         "max_total_attempts_per_run": 12},
                         expected_generation=generation)
        self.assertEqual(two["progress"]["items"]["accepted"], 3)
        self.assertEqual(two["budget_usage"]["attempts_remaining"], 9)
        with self.assertRaises(SyncRunError):
            self.service.resume(self.run, expected_generation=generation)
        three = self.drain(1, paused_limits={"max_in_flight": 1})
        self.assertEqual(three["policy"]["max_elapsed_seconds"], 7200)
        self.assertEqual(len(three["policy_history"]), 2)
        self.assertEqual(self.store.get_run()["policy_json"], frozen)
        code = """
import sys
from execution.sync_run_service import SyncRunService
from tests.execution.test_durable_sync_executor import ScriptedBackend, simple_child_builder
backend = ScriptedBackend()
service = SyncRunService(sys.argv[1], backend_factory=lambda _: backend,
                         derived_builder_factory=lambda _: simple_child_builder)
assert service.resume(sys.argv[2])["run_status"] == "completed"
service.resume(sys.argv[2])
assert [call[0] for call in backend.calls] == ["req-4", "req-5"]
"""
        subprocess.run([sys.executable, "-B", "-c", code, str(self.root), self.run],
                       cwd=Path(__file__).resolve().parents[2], check=True, timeout=30)
        self.assertEqual(len(self.store.list_item_results()), 6)
        self.assertEqual(self.store.verify_integrity(), [])

    def test_reject_before_safe_boundary_and_invalid_budgets(self):
        for engine, token in (("renpy", None), ("rpgmaker_mv", "queue:job:item")):
            with self.assertRaises(SyncRunError):
                self.service.pause(self.create(engine=engine, token=token))
        self.create()
        with self.assertRaises(SyncRunError):
            self.service.resume(self.run, paused_limits={"max_in_flight": 2})
        self.drain(1)
        for key, value in (("max_in_flight", 33), ("max_elapsed_seconds", 0),
                           ("max_total_attempts_per_run", 1), ("max_actual_cost", 5)):
            with self.assertRaises(SyncRunError):
                self.service.resume(self.run, paused_limits={key: value})
        self.assertEqual(self.service.status(self.run)["policy_history"], [])
        self.assertEqual(self.service.cancel(self.run)["run_status"], "cancelled")
        self.assertEqual(self.service.pause(self.run)["run_status"], "cancelled")

    def test_lease_write_denied_rolls_back_policy_and_resume(self):
        self.create()
        before = self.service.pause(self.run)
        self.assertEqual(before["run_status"], "paused")
        with self.store._tx() as conn:
            conn.execute("""
                CREATE TRIGGER deny_new_owner BEFORE INSERT ON leases
                BEGIN SELECT RAISE(ABORT, 'lease write denied'); END
            """)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "lease write denied"):
            self.service.resume(self.run, paused_limits={"max_in_flight": 2})
        after = self.service.status(self.run)
        self.assertEqual(after["dispatch_control"], before["dispatch_control"])
        self.assertEqual(after["policy_history"], [])
        self.assertEqual(after["revision"], before["revision"])
        self.assertFalse(self.backend.calls)

    def test_process_dies_while_draining_and_fresh_process_does_not_repay(self):
        self.create()
        code = """
import os, sys
from execution.sync_run_service import SyncRunService
from tests.execution.test_durable_sync_executor import ScriptedBackend, simple_child_builder

def crash(request, attempt):
    assert service.pause(sys.argv[2])["run_status"] == "pause_requested"
    os._exit(71)

service = SyncRunService(sys.argv[1], backend_factory=lambda _: ScriptedBackend(default=crash),
                         derived_builder_factory=lambda _: simple_child_builder)
service.resume(sys.argv[2])
"""
        child = subprocess.run([sys.executable, "-B", "-c", code, str(self.root), self.run],
                               cwd=Path(__file__).resolve().parents[2], timeout=30)
        self.assertEqual(child.returncode, 71)
        self.assertEqual(self.service.pause(self.run)["run_status"], "pause_requested")
        with self.store._tx() as conn:
            conn.execute("UPDATE leases SET expires_at = '2000-01-01'")
        self.assertEqual(self.service.pause(self.run)["run_status"], "paused")
        result = self.service.resume(self.run)
        self.assertEqual(result["progress"]["attempts"]["unknown"], 1)
        self.assertEqual([x[0] for x in self.backend.calls], [f"req-{i}" for i in range(1, 6)])

    def test_pause_between_prepare_and_dispatch_and_orphan_takeover(self):
        self.create(2)
        self.store.acquire_lease(owner_token="worker")
        first = self.store.prepare_attempt(request_id="req-0", owner_token="worker")
        self.store.dispatch_attempt(attempt_id=first, owner_token="worker")
        second = self.store.prepare_attempt(request_id="req-1", owner_token="worker")
        self.service.pause(self.run)
        with self.assertRaises(SyncRunError):
            self.store.dispatch_attempt(attempt_id=second, owner_token="worker")
        with self.store._tx() as conn:
            conn.execute("UPDATE leases SET expires_at = '2000-01-01'")
        paused = self.service.pause(self.run)
        self.assertEqual(paused["run_status"], "paused")
        self.assertEqual(paused["progress"]["attempts"]["unknown"], 1)
        self.assertEqual(self.service.resume(self.run)["run_status"], "completed_with_errors")
        self.assertEqual([x[0] for x in self.backend.calls], [f"req-{i}" for i in range(1, 6)])
        self.assertEqual(self.backend.calls[0][1], second)

    def test_pause_drains_mixed_receipts_and_preserves_accepted_winner(self):
        self.create(2)
        arrived = Barrier(3, timeout=10)
        release = Event()

        def respond(request, attempt):
            arrived.wait()
            if not release.wait(10):
                raise AssertionError("provider was not released")
            if request["request_id"] == "req-1":
                raise ProviderFailure(ErrorCategory.TIMEOUT, "timeout", outcome_unknown=True)
            return ProviderOutcome(accepted_items=request["expected_ids"])

        self.backend = ScriptedBackend(default=respond)
        with ThreadPoolExecutor(1) as pool:
            result = pool.submit(self.service.resume, self.run)
            try:
                arrived.wait()
                self.assertEqual(self.service.pause(self.run)["run_status"], "pause_requested")
            finally:
                release.set()
            paused = result.result(timeout=10)
        self.assertEqual(paused["progress"]["items"]["accepted"], 1)
        self.assertEqual(paused["progress"]["attempts"]["unknown"], 1)
        self.assertEqual(paused["progress"]["attempts"]["late_ignored"], 0)
        self.assertEqual(len(self.backend.calls), 2)
        self.backend = ScriptedBackend()
        self.service.resume(self.run, paused_limits={"max_in_flight": 1})
        self.assertEqual([x[0] for x in self.backend.calls], [f"req-{i}" for i in range(2, 6)])

    def test_cancel_after_last_receipt_wins_pause_release(self):
        self.create()
        original = SyncRunStore.dispatch_control
        observations = []

        def during_control(store):
            control = original(store)
            if (control["state"] == "pause_requested" and store.list_item_results()
                    and store.get_run()["status"] == "running"):
                observations.append(self.service.cancel(self.run)["run_status"])
            return control

        def respond(request, attempt):
            self.service.pause(self.run)
            return ProviderOutcome(accepted_items=request["expected_ids"])

        self.backend = ScriptedBackend(default=respond)
        with patch.object(SyncRunStore, "dispatch_control", during_control):
            result = self.service.resume(self.run)
        self.assertEqual(observations, ["cancel_requested"])
        self.assertEqual(result["run_status"], "cancelled")
        self.assertEqual(result["progress"]["items"]["accepted"], 1)
        self.assertEqual(result["progress"]["requests"]["cancelled"], 5)
        self.assertEqual(len(self.backend.calls), 1)
        with self.store._conn() as conn:
            self.assertIsNone(conn.execute("SELECT * FROM leases").fetchone())

    def _cancel_on_release(self):
        release = SyncRunStore.release_lease

        def cancel_first(store, *, owner_token):
            self.assertEqual(self.service.cancel(self.run)["run_status"], "cancel_requested")
            return release(store, owner_token=owner_token)

        return patch.object(SyncRunStore, "release_lease", cancel_first)

    def test_cancel_at_active_poll_exit_closes_pending_and_keeps_winner(self):
        self.create()
        self.backend = ScriptedBackend({"req-1": [
            ProviderFailure(ErrorCategory.RATE_LIMIT, "429", retry_after_seconds=30),
        ]})
        with self._cancel_on_release():
            result = self.service.resume(self.run, wait_for_backoff=False)
        self.assertEqual(result["dispatch_control"]["state"], "active")
        self.assertEqual(result["run_status"], "cancelled")
        self.assertEqual(result["progress"]["items"]["accepted"], 1)
        self.assertEqual(result["progress"]["requests"]["cancelled"], 5)
        self.assertFalse(self.service.cancel(self.run)["changed"])
        self.assertEqual(len(self.backend.calls), 2)
        with self.store._conn() as conn:
            self.assertIsNone(conn.execute("SELECT * FROM leases").fetchone())

    def test_pause_takeover_exports_cancelled_run(self):
        self.create()
        self.store.acquire_lease(owner_token="abandoned")
        attempt = self.store.prepare_attempt(request_id="req-0", owner_token="abandoned")
        self.store.dispatch_attempt(attempt_id=attempt, owner_token="abandoned")
        with self.store._tx() as conn:
            conn.execute("UPDATE leases SET expires_at='2000-01-01'")
        with self._cancel_on_release():
            result = self.service.pause(self.run)
        self.assertEqual(result["run_status"], "cancelled")
        self.assertEqual(result["progress"]["attempts"]["unknown"], 1)
        self.assertIn("run_manifest_json", result["artifacts"])
        self.assertFalse(self.backend.calls)

    def test_release_does_not_finish_cancel_with_outstanding_dispatch(self):
        self.create()
        self.store.acquire_lease(owner_token="worker")
        attempt = self.store.prepare_attempt(request_id="req-0", owner_token="worker")
        self.store.dispatch_attempt(attempt_id=attempt, owner_token="worker")
        self.store.cancel_intent()
        self.store.release_lease(owner_token="worker")
        self.assertEqual(self.store.get_run()["status"], "cancel_requested")
        self.assertEqual(self.store.get_attempt(attempt)["status"], "dispatched")

    def test_active_poll_restores_shared_cooldown_before_other_dispatch(self):
        from execution.durable_sync_executor import DurableSyncExecutor

        self.create()
        self.backend = ScriptedBackend({"req-0": [ProviderFailure(ErrorCategory.RATE_LIMIT, "429")]})

        def poll():
            return DurableSyncExecutor(
                self.store, self.backend, derived_request_builder=simple_child_builder, clock=lambda: 0,
            ).run(wait_for_backoff=False)

        with (patch("execution.sync_retry_policy.random.SystemRandom.uniform", return_value=0),
              patch("execution.durable_sync_executor.utcnow_iso", return_value="2000-01-01T00:00:00.000000Z")):
            self.assertEqual(poll()["dispatch_control"]["generation"], 0)
            self.assertEqual(len(self.backend.calls), 1)
            poll()
            self.assertEqual(len(self.backend.calls), 1)
        with patch("execution.durable_sync_executor.utcnow_iso", return_value="2000-01-01T00:00:00.500000Z"):
            self.assertEqual(poll()["run_status"], "completed")
        self.assertEqual(len(self.backend.calls), 7)

    def test_legacy_rate_limit_uses_individual_deadline_when_shared_field_absent(self):
        self.create()
        self.backend = ScriptedBackend({"req-0": [
            ProviderFailure(ErrorCategory.RATE_LIMIT, "429", retry_after_seconds=30),
        ]})
        self.service.resume(self.run, wait_for_backoff=False)
        with self.store._tx() as conn:
            conn.execute("UPDATE attempts SET error_safe_details_json = '{}'")
        deadline = self.store.get_request("req-0")["next_eligible_at"]
        self.assertEqual(self.store.rate_limit_deadlines(), [deadline])
        self.service.resume(self.run, wait_for_backoff=False)
        self.assertEqual(len(self.backend.calls), 1)

    def test_shared_429_cooldown_survives_zero_jitter_and_restart(self):
        from execution.durable_sync_executor import DurableSyncExecutor

        self.create()

        def fail(request, attempt):
            self.service.pause(self.run)
            raise ProviderFailure(ErrorCategory.RATE_LIMIT, "429")

        self.backend = ScriptedBackend(default=fail)
        executor = DurableSyncExecutor(self.store, self.backend,
                                       derived_request_builder=simple_child_builder, clock=lambda: 0)
        now = "2000-01-01T00:00:00.000000Z"
        with (patch("execution.sync_retry_policy.random.SystemRandom.uniform", return_value=0),
              patch("execution.durable_sync_executor.utcnow_iso", return_value=now)):
            self.assertEqual(executor.run()["run_status"], "paused")
            self.assertEqual(executor.concurrency_gate.can_dispatch(0), (False, 0.5))
            self.assertEqual(self.store.get_request("req-0")["next_eligible_at"], now)
            self.backend = ScriptedBackend()
            self.service.resume(self.run, wait_for_backoff=False)
            self.assertFalse(self.backend.calls)
        with patch("execution.durable_sync_executor.utcnow_iso", return_value="2000-01-01T00:00:00.500000Z"):
            self.assertEqual(self.service.resume(self.run, wait_for_backoff=False)["run_status"], "completed")
        self.assertEqual(len(self.backend.calls), 6)

    def test_pause_interrupts_sleep_and_rejects_exhausted_wall_time(self):
        from execution.durable_sync_executor import DurableSyncExecutor

        self.create()
        self.backend = ScriptedBackend(default=ProviderFailure(
            ErrorCategory.RATE_LIMIT, "429", retry_after_seconds=30,
        ))
        def interrupt(seconds):
            self.assertLessEqual(seconds, 0.5)
            self.service.pause(self.run)

        executor = DurableSyncExecutor(self.store, self.backend,
                                       derived_request_builder=simple_child_builder, sleep=interrupt)
        self.assertEqual(executor.run(wait_for_backoff=True)["run_status"], "paused")
        self.assertEqual(len(self.backend.calls), 1)
        with self.store._tx() as conn:
            conn.execute("UPDATE runs SET first_dispatched_at='2020-01-01T00:00:00Z'")
        with self.assertRaises(SyncRunError):
            self.service.resume(self.run, paused_limits={"max_elapsed_seconds": 5})
        self.assertEqual(self.service.status(self.run)["budget_usage"]["remaining_seconds"], 0)
        self.assertEqual(len(self.backend.calls), 1)

    def test_pause_during_backoff_and_unknown_in_flight(self):
        self.create()

        def failure(request, attempt):
            self.service.pause(self.run)
            raise ProviderFailure(ErrorCategory.RATE_LIMIT, "429", retry_after_seconds=30)

        self.backend = ScriptedBackend(default=failure)
        paused = self.service.resume(self.run)
        self.assertEqual(paused["run_status"], "paused")
        self.assertEqual(len(self.backend.calls), 1)
        self.assertEqual(paused["progress"]["requests"]["retryable_failed"], 1)
        self.assertTrue(self.store.get_request("req-0")["next_eligible_at"])
        self.service.resume(self.run, wait_for_backoff=False)
        self.assertEqual(len(self.backend.calls), 1)

        self.create()
        def timeout(request, attempt):
            self.service.pause(self.run)
            raise ProviderFailure(ErrorCategory.TIMEOUT, "timeout", outcome_unknown=True)

        self.backend = ScriptedBackend({"req-0": [timeout]})
        self.assertEqual(self.service.resume(self.run)["progress"]["attempts"]["unknown"], 1)
        self.service.resume(self.run)
        self.assertEqual(sum(x[0] == "req-0" for x in self.backend.calls), 1)
