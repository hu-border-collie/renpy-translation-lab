"""Unit and fault-injection tests for P6 queue budget, billing risk, and recovery (#722)."""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from execution import queue_policy as qp
from execution.queue_contracts import (
    AttemptStatus,
    ItemStatus,
    JobStatus,
    QueueError,
    QueueErrorCode,
    QueueMode,
)
from execution.queue_store import QueueStore
from execution.queue_worker import QueueService, QueueWorker, StageExecutionResult


def _items(n: int) -> list[dict[str, str]]:
    return [
        {
            "project_id": f"p{i}",
            "project_key": f"p{i}-key",
            "project_name": f"Proj {i}",
            "project_root": f"/tmp/Proj_{i}",
        }
        for i in range(1, n + 1)
    ]


class _ScriptedRunner:
    def __init__(self, handler: Callable[[Mapping[str, Any]], StageExecutionResult]) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def run(
        self,
        claim: Mapping[str, Any],
        *,
        on_spawn: Callable[[int, float | None, Sequence[str], str], None],
        on_heartbeat: Callable[[], None],
    ) -> StageExecutionResult:
        self.calls.append(dict(claim))
        on_spawn(12345, None, ["fake-stage", str(claim["stage_name"])], "")
        on_heartbeat()
        return self._handler(claim)


class QueuePolicyUnitTests(unittest.TestCase):
    def test_cumulative_run_ledger_survives_adoption_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = QueueStore(Path(tmp) / "queue.sqlite3")
            job = store.create_job(QueueMode.TRANSLATE_ONLY, _items(1), options={"budget_usd": 1})
            jid, iid = job["job_id"], job["items"][0]["item_id"]

            def record(attempt, run, amount, missing=0):
                usage = {"actual_cost": amount, "total_tokens": 100, "missing_cost_attempts": missing,
                         "missing_cost_reserved": 0.25 if missing else 0.0}
                records = qp.extract_attempt_cost_records(
                    "translate", attempt, {"run_id": run, "progress": {"usage": usage}},
                    attempt_status=AttemptStatus.FAILED,
                )
                store.settle_attempt_budget(jid, iid, "translate", attempt, records)
                return store.get_job_budget_summary(jid)

            record("a", "run1", 0.1)
            adopted = record("b", "run1", 0.1)
            self.assertAlmostEqual(adopted["actual_usd"], 0.1)
            self.assertEqual(adopted["actual_known_entries"], 1)
            self.assertAlmostEqual(record("c", "run1", 0.2)["actual_usd"], 0.2)
            self.assertAlmostEqual(record("a", "run1", 0.1)["actual_usd"], 0.2)
            mixed = record("d", "run2", 0.1, missing=1)
            self.assertAlmostEqual(mixed["actual_usd"], 0.3)
            self.assertEqual(mixed["unknown_cost_entries"], 1)
            self.assertAlmostEqual(mixed["reserved_usd"], 0.25)
            self.assertIsNone(mixed["remaining_budget_usd"])

    def test_non_usd_or_minimum_only_does_not_authorize_dispatch(self):
        for cost in ({"estimated_cost_max": 1, "currency": "EUR"}, {"estimated_cost_min": 1}):
            estimate = qp.estimate_stage_dispatch(
                {"stage_name": "translate"}, job_options={"stage_estimates": {"translate": cost}},
            )
            decision = qp.evaluate_dispatch_budget(budget_usd=10, ledger_summary={}, stage_estimate=estimate)
            self.assertFalse(decision.allow)
            self.assertEqual(decision.pause_code, qp.QueuePauseCode.PRICING_UNKNOWN.value)

    def test_four_categories_estimation_and_actual_separation(self):
        self.assertEqual(qp.category_for_prepare_step("glossary_keywords"), qp.BillingCategory.KEYWORDS)
        self.assertEqual(qp.category_for_prepare_step("project_analysis_generate"), qp.BillingCategory.PROJECT_ANALYSIS)
        self.assertEqual(qp.category_for_prepare_step("source_index"), qp.BillingCategory.EMBEDDING)
        self.assertEqual(qp.category_for_prepare_step("rag"), qp.BillingCategory.EMBEDDING)
        self.assertIsNone(qp.category_for_prepare_step("generate_template"))

        records = qp.extract_attempt_cost_records(
            "prepare",
            "att-1",
            {
                "steps": [
                    {
                        "name": "glossary_keywords",
                        "status": "executed",
                        "details": {"cost": {"estimated_cost_min": 0.1, "estimated_cost_max": 0.3, "actual_cost": 0.22}},
                    },
                    {
                        "name": "project_analysis_generate",
                        "status": "executed",
                        "details": {"cost": {"estimated_cost_min": 0.05, "estimated_cost_max": 0.15}},
                    },
                    {
                        "name": "source_index",
                        "status": "executed",
                        "details": {"cost": {"actual_usd": 0.04, "total_tokens": 2000}},
                    },
                    {
                        "name": "rag",
                        "status": "executed",
                        "details": {"cost": {"actual_usd": 0.06, "total_tokens": 3000}},
                    },
                ]
            },
            attempt_status=AttemptStatus.SUCCEEDED,
        )
        by_cat = {r["category"]: r for r in records}
        self.assertAlmostEqual(by_cat["keywords"]["actual_usd"], 0.22)
        self.assertEqual(by_cat["keywords"]["status"], "settled")
        # Missing actual cost MUST stay None and NEVER masquerade as estimate!
        self.assertIsNone(by_cat["project_analysis"]["actual_usd"])
        self.assertEqual(by_cat["project_analysis"]["status"], "unknown_cost")
        self.assertAlmostEqual(by_cat["embedding"]["actual_usd"], 0.10)
        self.assertEqual(by_cat["embedding"]["total_tokens"], 5000)

    def test_evaluate_dispatch_budget_gates(self):
        # Non-billable always allowed.
        self.assertTrue(
            qp.evaluate_dispatch_budget(
                budget_usd=0.01,
                ledger_summary={"unknown_cost_entries": 2, "unknown_outcome_entries": 1},
                stage_estimate={"billable": False, "pricing_status": "not_billable"},
            ).allow
        )
        # Unknown pricing pauses entire queue when budget is set.
        d_price = qp.evaluate_dispatch_budget(
            budget_usd=5.0,
            ledger_summary={},
            stage_estimate={"billable": True, "category": "translation", "pricing_status": "unknown"},
        )
        self.assertFalse(d_price.allow)
        self.assertEqual(d_price.pause_code, qp.QueuePauseCode.PRICING_UNKNOWN.value)

        # Prior unknown cost pauses.
        d_cost = qp.evaluate_dispatch_budget(
            budget_usd=5.0,
            ledger_summary={"unknown_cost_entries": 1},
            stage_estimate={"billable": True, "category": "translation", "pricing_status": "known", "estimated_max_usd": 0.5},
        )
        self.assertFalse(d_cost.allow)
        self.assertEqual(d_cost.pause_code, qp.QueuePauseCode.COST_UNKNOWN.value)

        # Unacknowledged outcome_unknown pauses.
        d_unk = qp.evaluate_dispatch_budget(
            budget_usd=5.0,
            ledger_summary={"unknown_outcome_entries": 1},
            stage_estimate={"billable": True, "category": "translation", "pricing_status": "known", "estimated_max_usd": 0.5},
        )
        self.assertFalse(d_unk.allow)
        self.assertEqual(d_unk.pause_code, qp.QueuePauseCode.OUTCOME_UNKNOWN.value)

        # Remaining budget includes in-flight reservations!
        d_budget = qp.evaluate_dispatch_budget(
            budget_usd=1.0,
            ledger_summary={"actual_usd": 0.4, "reserved_usd": 0.4},
            stage_estimate={"billable": True, "category": "translation", "pricing_status": "known", "estimated_max_usd": 0.3},
        )
        self.assertFalse(d_budget.allow)
        self.assertEqual(d_budget.pause_code, qp.QueuePauseCode.BUDGET_EXCEEDED.value)

        # Exact fit allowed and reserves estimated_max_usd.
        d_ok = qp.evaluate_dispatch_budget(
            budget_usd=1.0,
            ledger_summary={"actual_usd": 0.4, "reserved_usd": 0.4},
            stage_estimate={"billable": True, "category": "translation", "pricing_status": "known", "estimated_max_usd": 0.2},
        )
        self.assertTrue(d_ok.allow)
        self.assertAlmostEqual(d_ok.reserve_usd, 0.2)

    def test_failure_classification_matrix(self):
        policy = qp.QueueRetryPolicy(max_safe_retries=2, backoff_base_seconds=1.0, backoff_cap_seconds=5.0)
        # Single-project prepare/snapshot mismatch -> isolate & continue.
        c_iso = qp.classify_stage_failure(
            stage_name="prepare",
            attempt_status=AttemptStatus.BLOCKED,
            error_code="SNAPSHOT_MISMATCH",
            error_message="changed",
            retry_policy=policy,
        )
        self.assertEqual(c_iso.disposition, qp.RecoveryDisposition.ISOLATE_AND_CONTINUE)

        # Safe rate-limit retry with bounded exponential backoff, then isolate.
        c_r1 = qp.classify_stage_failure(
            stage_name="translate",
            attempt_status=AttemptStatus.FAILED,
            error_code="HTTP_429",
            result={"model_calls_dispatched": False},
            attempt_ordinal=1,
            retry_policy=policy,
        )
        self.assertEqual(c_r1.disposition, qp.RecoveryDisposition.SAFE_RETRY_BACKOFF)
        self.assertAlmostEqual(c_r1.backoff_seconds, 1.0)
        c_r2 = qp.classify_stage_failure(
            stage_name="translate",
            attempt_status=AttemptStatus.FAILED,
            error_code="HTTP_429",
            result={"model_calls_dispatched": False},
            attempt_ordinal=2,
            retry_policy=policy,
        )
        self.assertEqual(c_r2.disposition, qp.RecoveryDisposition.SAFE_RETRY_BACKOFF)
        self.assertAlmostEqual(c_r2.backoff_seconds, 2.0)
        c_r3 = qp.classify_stage_failure(
            stage_name="translate",
            attempt_status=AttemptStatus.FAILED,
            error_code="HTTP_429",
            result={"model_calls_dispatched": False},
            attempt_ordinal=3,
            retry_policy=policy,
        )
        self.assertEqual(c_r3.disposition, qp.RecoveryDisposition.ISOLATE_AND_CONTINUE)

        # Insufficient balance / quota -> pause all.
        c_bal = qp.classify_stage_failure(
            stage_name="translate",
            attempt_status=AttemptStatus.FAILED,
            error_code="INSUFFICIENT_BALANCE",
            retry_policy=policy,
        )
        self.assertEqual(c_bal.disposition, qp.RecoveryDisposition.PAUSE_ALL_BUDGET_OR_BALANCE)
        self.assertEqual(c_bal.pause_code, qp.QueuePauseCode.INSUFFICIENT_BALANCE.value)

        # outcome_unknown -> block without auto-retry.
        c_unk = qp.classify_stage_failure(
            stage_name="translate",
            attempt_status=AttemptStatus.OUTCOME_UNKNOWN,
            error_code="QUEUE_TRANSLATE_OUTCOME_UNKNOWN",
            retry_policy=policy,
        )
        self.assertEqual(c_unk.disposition, qp.RecoveryDisposition.BLOCK_OUTCOME_UNKNOWN)


class QueueBudgetAndRecoveryIntegrationTests(unittest.TestCase):
    def test_final_translation_overspend_pauses_before_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = QueueStore(Path(tmp) / "queue.sqlite3")
            job = store.create_job(QueueMode.PREPARE_AND_TRANSLATE, _items(1), options={"budget_usd": 1})
            runner = _ScriptedRunner(lambda c: StageExecutionResult(
                status=AttemptStatus.SUCCEEDED,
                result=({"preflight": {"cost": {"status": "known", "estimated_cost_max": 0.1}}}
                        if c["stage_name"] == "prepare"
                        else {"progress": {"usage": {"actual_cost": 2}}, "model_calls_dispatched": True}),
            ))
            snap = QueueWorker(store, stage_runner=runner).run_job(job["job_id"])
            self.assertEqual([c["stage_name"] for c in runner.calls], ["prepare", "translate"])
            self.assertEqual(runner.calls[-1]["remaining_usd"], 1)
            self.assertEqual(snap["status"], "paused")
            self.assertEqual(snap["pause_code"], qp.QueuePauseCode.BUDGET_EXCEEDED.value)
            self.assertEqual(snap["budget"]["actual_usd"], 2)


    def test_schema_v1_migrates_seamlessly_to_v2(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "v1.sqlite3"
            conn = sqlite3.connect(str(db_path))
            try:
                conn.execute("CREATE TABLE schema_meta (version INTEGER PRIMARY KEY, created_by TEXT NOT NULL, created_at TEXT NOT NULL)")
                conn.execute("INSERT INTO schema_meta VALUES (1, 'old', '2026-01-01T00:00:00Z')")
                conn.execute("CREATE TABLE jobs (job_id TEXT PRIMARY KEY, mode TEXT NOT NULL, status TEXT NOT NULL, options_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL, updated_at TEXT NOT NULL, started_at TEXT, finished_at TEXT, pause_reason TEXT NOT NULL DEFAULT '', stop_reason TEXT NOT NULL DEFAULT '', error_code TEXT NOT NULL DEFAULT '', error_message TEXT NOT NULL DEFAULT '')")
                conn.execute("CREATE TABLE job_items (item_id TEXT PRIMARY KEY, job_id TEXT NOT NULL, position INTEGER NOT NULL, project_id TEXT NOT NULL DEFAULT '', project_key TEXT NOT NULL, project_name TEXT NOT NULL DEFAULT '', project_root TEXT NOT NULL, run_config_path TEXT NOT NULL DEFAULT '', bound_run_id TEXT NOT NULL DEFAULT '', active_run_id TEXT NOT NULL DEFAULT '', status TEXT NOT NULL, current_stage TEXT NOT NULL DEFAULT '', skip_reason TEXT NOT NULL DEFAULT '', error_code TEXT NOT NULL DEFAULT '', error_message TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL)")
                conn.execute("CREATE TABLE item_stages (item_id TEXT NOT NULL, job_id TEXT NOT NULL, stage_name TEXT NOT NULL, stage_order INTEGER NOT NULL, status TEXT NOT NULL, attempt_count INTEGER NOT NULL DEFAULT 0, run_id TEXT NOT NULL DEFAULT '', error_code TEXT NOT NULL DEFAULT '', error_message TEXT NOT NULL DEFAULT '', result_json TEXT NOT NULL DEFAULT '{}', updated_at TEXT NOT NULL, PRIMARY KEY (item_id, stage_name))")
                conn.execute("CREATE TABLE stage_attempts (attempt_id TEXT PRIMARY KEY, job_id TEXT NOT NULL, item_id TEXT NOT NULL, stage_name TEXT NOT NULL, ordinal INTEGER NOT NULL, status TEXT NOT NULL, worker_id TEXT NOT NULL DEFAULT '', child_pid INTEGER, child_started_at TEXT, child_create_time REAL, child_command_json TEXT NOT NULL DEFAULT '[]', run_id TEXT NOT NULL DEFAULT '', exit_code INTEGER, log_path TEXT NOT NULL DEFAULT '', error_code TEXT NOT NULL DEFAULT '', error_message TEXT NOT NULL DEFAULT '', result_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL, finished_at TEXT)")
                conn.execute("CREATE TABLE worker_leases (lease_key TEXT PRIMARY KEY, worker_id TEXT NOT NULL, worker_pid INTEGER NOT NULL, worker_create_time REAL, job_id TEXT NOT NULL DEFAULT '', acquired_at TEXT NOT NULL, heartbeat_at TEXT NOT NULL, lease_expires_at TEXT NOT NULL)")
                conn.execute("CREATE TABLE queue_events (event_seq INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL DEFAULT '', item_id TEXT NOT NULL DEFAULT '', stage_name TEXT NOT NULL DEFAULT '', event_type TEXT NOT NULL, payload_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL)")
                conn.commit()
            finally:
                conn.close()

            store = QueueStore(db_path)
            job = store.create_job(QueueMode.PREPARE_ONLY, _items(1))
            self.assertIn("budget", job)
            check = sqlite3.connect(str(db_path))
            try:
                versions = [r[0] for r in check.execute("SELECT version FROM schema_meta ORDER BY version").fetchall()]
                self.assertEqual(versions, [1, 2])
            finally:
                check.close()

    def test_worker_budget_pause_isolate_backoff_and_balance_pause(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = QueueStore(Path(tmp) / "queue.sqlite3")

            # 1) Budget exceeded pauses entire queue before dispatching project 2.
            job = store.create_job(
                QueueMode.TRANSLATE_ONLY,
                _items(2),
                options={
                    "budget_usd": 1.0,
                    "item_estimates": {
                        "p1": {"status": "known", "estimated_cost_min": 0.4, "estimated_cost_max": 0.6, "currency": "USD"},
                        "p2": {"status": "known", "estimated_cost_min": 0.4, "estimated_cost_max": 0.6, "currency": "USD"},
                    },
                },
            )
            runner = _ScriptedRunner(
                lambda claim: StageExecutionResult(
                    status=AttemptStatus.SUCCEEDED,
                    result=(
                        {"progress": {"usage": {"actual_cost": 0.55, "currency": "USD"}}, "model_calls_dispatched": True}
                        if claim["stage_name"] == "translate"
                        else {"check_conclusion": {"check_status": "ok", "writeback_gate": {"decision": "allow"}}}
                    ),
                )
            )
            snap = QueueWorker(store, stage_runner=runner).run_job(job["job_id"])
            self.assertEqual(snap["status"], JobStatus.PAUSED.value)
            self.assertEqual(snap["pause_code"], qp.QueuePauseCode.BUDGET_EXCEEDED.value)
            self.assertEqual(snap["items"][0]["status"], ItemStatus.SUCCEEDED.value)
            self.assertEqual(snap["items"][1]["status"], ItemStatus.PENDING.value)
            self.assertAlmostEqual(snap["budget"]["actual_usd"], 0.55)
            self.assertAlmostEqual(snap["budget"]["remaining_budget_usd"], 0.45)

            # 2) Safe retry backoff retries transient 429 once without duplicating spend, then succeeds.
            sleeps: list[float] = []
            seen = {"count": 0}
            job_retry = store.create_job(
                QueueMode.TRANSLATE_ONLY,
                _items(1),
                options={"retry_policy": {"max_safe_retries": 2, "backoff_base_seconds": 1.5, "backoff_cap_seconds": 10.0}},
            )

            def _retry_handler(claim: Mapping[str, Any]) -> StageExecutionResult:
                if claim["stage_name"] == "translate":
                    seen["count"] += 1
                    if seen["count"] == 1:
                        return StageExecutionResult(
                            status=AttemptStatus.FAILED,
                            error_code="HTTP_429",
                            error_message="rate limited",
                            result={"model_calls_dispatched": False},
                        )
                    return StageExecutionResult(
                        status=AttemptStatus.SUCCEEDED,
                        result={"progress": {"usage": {"actual_cost": 0.12, "currency": "USD"}}, "model_calls_dispatched": True},
                    )
                return StageExecutionResult(status=AttemptStatus.SUCCEEDED, result={})

            snap_r = QueueWorker(store, stage_runner=_ScriptedRunner(_retry_handler), sleep_fn=sleeps.append).run_job(job_retry["job_id"])
            self.assertEqual(snap_r["status"], JobStatus.COMPLETED.value)
            self.assertEqual(sleeps, [1.5])
            self.assertAlmostEqual(snap_r["budget"]["actual_usd"], 0.12)

            # 3) Insufficient balance pauses the entire queue and leaves item pending.
            job_bal = store.create_job(QueueMode.TRANSLATE_ONLY, _items(2))
            snap_bal = QueueWorker(
                store,
                stage_runner=_ScriptedRunner(
                    lambda _c: StageExecutionResult(
                        status=AttemptStatus.FAILED,
                        error_code="INSUFFICIENT_BALANCE",
                        error_message="账户余额不足",
                        result={"model_calls_dispatched": False},
                    )
                ),
            ).run_job(job_bal["job_id"])
            self.assertEqual(snap_bal["status"], JobStatus.PAUSED.value)
            self.assertEqual(snap_bal["pause_code"], qp.QueuePauseCode.INSUFFICIENT_BALANCE.value)
            self.assertEqual(snap_bal["items"][0]["status"], ItemStatus.PENDING.value)

    def test_fault_injection_outcome_unknown_crash_idempotency_and_ack_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "queue.sqlite3"
            store = QueueStore(db_path)
            job = store.create_job(
                QueueMode.TRANSLATE_ONLY,
                _items(2),
                options={
                    "budget_usd": 5.0,
                    "item_estimates": {
                        "p1": {"status": "known", "estimated_cost_min": 0.2, "estimated_cost_max": 0.5, "currency": "USD"},
                        "p2": {"status": "known", "estimated_cost_min": 0.2, "estimated_cost_max": 0.5, "currency": "USD"},
                    },
                },
            )
            job_id = job["job_id"]
            item_1 = job["items"][0]

            # Crash & idempotent double settlement: cost counted exactly once.
            store.mark_job_running(job_id)
            claim = store.claim_next_stage(job_id, "w1")
            assert claim is not None
            store.reserve_attempt_budget(
                job_id, item_1["item_id"], "translate", claim["attempt_id"],
                category="translation", estimated_min_usd=0.2, estimated_max_usd=0.5, reserved_usd=0.5, pricing_status="known",
            )
            rec = [{"category": "translation", "status": "settled", "actual_usd": 0.33, "estimated_min_usd": 0.2, "estimated_max_usd": 0.5}]
            store.settle_attempt_budget(job_id, item_1["item_id"], "translate", claim["attempt_id"], rec)
            store.settle_attempt_budget(job_id, item_1["item_id"], "translate", claim["attempt_id"], rec)
            summary = store.get_job_budget_summary(job_id)
            self.assertAlmostEqual(summary["actual_usd"], 0.33)
            self.assertAlmostEqual(summary["reserved_usd"], 0.0)

            # Complete as outcome_unknown with ledger evidence -> retry MUST require explicit ack!
            store.settle_attempt_budget(
                job_id,
                item_1["item_id"],
                "translate",
                claim["attempt_id"],
                [{"category": "translation", "status": "outcome_unknown", "actual_usd": None, "evidence": {"run_id": "run-unk-1", "error_code": "TIMEOUT"}}],
            )
            store.complete_attempt(
                claim["attempt_id"],
                status=AttemptStatus.OUTCOME_UNKNOWN,
                run_id="run-unk-1",
                error_code="QUEUE_TRANSLATE_OUTCOME_UNKNOWN",
                error_message="timeout after dispatch",
            )

            # Re-open store (simulated restart): cumulative ledger & evidence intact.
            store2 = QueueStore(db_path)
            service = QueueService(db_path)
            snap = store2.get_job_snapshot(job_id)
            self.assertEqual(snap["budget"]["unknown_outcome_entries"], 1)
            self.assertIsNone(snap["budget"]["remaining_budget_usd"])

            with self.assertRaises(QueueError) as ctx:
                service.retry_item(job_id, item_1["item_id"])
            self.assertEqual(ctx.exception.code, QueueErrorCode.QUEUE_OUTCOME_UNKNOWN_ACK_REQUIRED)
            self.assertTrue(ctx.exception.details["evidence"])

            # Explicit acknowledgement allows retry while keeping evidence row intact.
            retried = service.retry_item(job_id, item_1["item_id"], ack_unknown_billing=True)
            self.assertEqual(retried["items"][0]["status"], ItemStatus.PENDING.value)
            self.assertEqual(retried["budget"]["unknown_outcome_entries"], 0)
            self.assertEqual(len(retried["budget"]["entries"]), 1)
            self.assertIsNotNone(retried["budget"]["entries"][0]["acknowledged_at"])


if __name__ == "__main__":
    unittest.main()
