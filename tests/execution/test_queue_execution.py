"""Tests for #720 serial Durable Sync execution, resumable recovery, and bound-run check (P4)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from execution import project_run_config as prc
from execution import sync_run_contracts
from execution.queue_contracts import (
    AttemptStatus,
    ItemStatus,
    JobStatus,
    QueueError,
    QueueErrorCode,
    QueueMode,
    StageStatus,
)
from execution.queue_execution import (
    QUEUE_CHECK_WRITEBACK_VIOLATION,
    QUEUE_TRANSLATE_OUTCOME_UNKNOWN,
    QUEUE_TRANSLATE_PARTIAL_FAILURE,
    build_queue_client_token,
    run_project_check,
    run_project_translate,
    validate_explicit_run_id,
)
from execution.queue_prepare import hash_directory_files
from execution.queue_store import QueueStore
from execution.queue_worker import QueueService, QueueWorker, StageExecutionResult
from execution.sync_run_service import SyncRunService
from execution.sync_run_store import SyncRunStore
from tests.execution.test_sync_run_service import child_builder, plan_build


def _seed_renpy_project(project_root: Path, *, tl_content: str) -> Path:
    orig_game = project_root / "original" / "game"
    orig_game.mkdir(parents=True, exist_ok=True)
    (orig_game / "options.rpy").write_text('define config.version = "1.0.0"\n', encoding="utf-8")
    (orig_game / "script.rpy").write_text('label start:\n    "Hello world."\n', encoding="utf-8")

    work_game = project_root / "work" / "game"
    work_game.mkdir(parents=True, exist_ok=True)
    (work_game / "options.rpy").write_text('define config.version = "1.0.0"\n', encoding="utf-8")
    (work_game / "script.rpy").write_text('label start:\n    "Hello world."\n', encoding="utf-8")
    tl_dir = work_game / "tl" / "schinese"
    tl_dir.mkdir(parents=True, exist_ok=True)
    (tl_dir / "script.rpy").write_text(tl_content, encoding="utf-8")
    return project_root


def _make_cfg_and_keys(root: Path, *, keys: list[str] | None = None) -> tuple[Path, Path]:
    cfg_path = root / "translator_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "engine": "renpy",
                "game_root": str(root / "unrelated_global"),
                "tl_subdir": "game/tl/schinese",
                "prepare": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )
    keys_path = root / "api_keys.json"
    keys_path.write_text(
        json.dumps({"api_keys": list(keys if keys is not None else ["synthetic-key"])}),
        encoding="utf-8",
    )
    return cfg_path, keys_path


def _clean_env() -> dict[str, str]:
    return {
        k: v
        for k, v in os.environ.items()
        if k not in {"GEMINI_API_KEY", "GOOGLE_API_KEY", "SA_GEMINI_API_KEY"}
    }


def _fake_preflight(pending: int = 2, *, completion: str = "confirmed", risks: list[dict] | None = None) -> dict:
    return {
        "status": "blocked" if any(r.get("severity") == "error" for r in (risks or ())) else "ready",
        "counts": {"files_with_pending": 1 if pending else 0, "pending_items": pending, "chunks": 1 if pending else 0},
        "coverage": {"completion": completion},
        "risks": list(risks or ()),
    }


def _create_durable_store_with_state(
    sync_runs_dir: Path,
    *,
    client_token: str,
    target_state: str,
) -> tuple[str, SyncRunStore]:
    """Create a real SQLite durable Sync run on disk in the desired state for recovery tests."""
    run_id = sync_run_contracts.build_run_id(client_token)
    pb = plan_build()
    pb["requests"] = [
        dict(pb["requests"][0], request_id="req-1", expected_ids=["item-1"]),
        {
            **pb["requests"][0],
            "request_id": "req-2",
            "expected_ids": ["item-2"],
            "user_prompt": "Second chunk",
        },
    ]
    pb["plan"]["chunks"] = [{"chunk_id": "c1"}, {"chunk_id": "c2"}]
    store, _ = SyncRunStore.bootstrap(
        sync_runs_dir,
        run_id,
        plan=pb["plan"],
        requests=pb["requests"],
        client_token=client_token,
        executor_policy={"max_attempts_per_request": 2},
    )
    if target_state == "planned":
        return run_id, store

    owner = "test-owner"
    store.acquire_lease(owner_token=owner)
    att1 = store.prepare_attempt(request_id="req-1", owner_token=owner)
    store.dispatch_attempt(attempt_id=att1, owner_token=owner)
    store.record_success(
        attempt_id=att1,
        owner_token=owner,
        accepted_items=["item-1"],
        usage_metadata={"total_token_count": 100},
    )
    if target_state == "completed":
        att2 = store.prepare_attempt(request_id="req-2", owner_token=owner)
        store.dispatch_attempt(attempt_id=att2, owner_token=owner)
        store.record_success(
            attempt_id=att2,
            owner_token=owner,
            accepted_items=["item-2"],
            usage_metadata={"total_token_count": 100},
        )
        store.finalize_run(owner_token=owner)
    elif target_state == "running_clean_pending":
        # req-1 succeeded, req-2 is cleanly pending with 0 in_flight & 0 outcome_unknown.
        pass
    elif target_state == "running_in_flight":
        att2 = store.prepare_attempt(request_id="req-2", owner_token=owner)
        store.dispatch_attempt(attempt_id=att2, owner_token=owner)
    elif target_state == "outcome_unknown":
        att2 = store.prepare_attempt(request_id="req-2", owner_token=owner)
        store.dispatch_attempt(attempt_id=att2, owner_token=owner)
        store.mark_outcome_unknown(
            attempt_id=att2,
            owner_token=owner,
            reason_code="connection_dropped",
        )
    elif target_state == "completed_with_errors":
        att2 = store.prepare_attempt(request_id="req-2", owner_token=owner)
        store.dispatch_attempt(attempt_id=att2, owner_token=owner)
        store.record_failure(
            attempt_id=att2,
            owner_token=owner,
            error_category=sync_run_contracts.ErrorCategory.CONTENT_POLICY,
            error_reason_code="policy_refused",
            terminal=True,
        )
        store.finalize_run(owner_token=owner)
    store.release_lease(owner_token=owner)
    return run_id, store


class QueueExecutionTests(unittest.TestCase):
    def test_validate_explicit_run_id_rejects_empty_and_latest(self):
        for bad in ("", "   ", "latest", "--latest", "LATEST", "not-a-run-id"):
            with self.subTest(bad=bad), self.assertRaises(QueueError):
                validate_explicit_run_id(bad)
        valid = sync_run_contracts.build_run_id("queue:j1:i1")
        self.assertEqual(validate_explicit_run_id(valid), valid)

    def test_translate_and_check_complete_without_writeback_even_when_gate_allow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tl_text = 'translate schinese start_0001:\n    # "Hello world."\n    ""\n'
            proj = _seed_renpy_project(root / "Game_Full", tl_content=tl_text)
            cfg_path, keys_path = _make_cfg_and_keys(root)
            rc = prc.resolve_project_run_config(
                project_root=proj,
                isolation_root=root / "iso",
                base_config_path=cfg_path,
                api_keys_file=keys_path,
            )
            orig_hashes = hash_directory_files(proj / "original" / "game")
            tl_hashes = hash_directory_files(proj / "work" / "game" / "tl" / "schinese")
            token = build_queue_client_token("job-1", "item-1")
            run_id = sync_run_contracts.build_run_id(token)
            calls: list[str] = []

            def _start(tok: str, _rid_file: str) -> dict:
                calls.append(f"start:{tok}")
                return {
                    "run_id": run_id,
                    "run_status": "completed",
                    "next_action": "none",
                    "progress": {
                        "items": {"accepted": 2, "expected": 2, "unresolved": 0},
                        "requests": {"total": 1, "pending": 0, "in_flight": 0, "outcome_unknown": 0},
                    },
                }

            with mock.patch.dict(os.environ, _clean_env(), clear=True):
                tx_res = run_project_translate(
                    rc,
                    client_token=token,
                    preflight_fn=lambda: _fake_preflight(2),
                    start_fn=_start,
                )
            self.assertEqual(calls, [f"start:{token}"])
            self.assertEqual(tx_res["status"], "completed")
            self.assertEqual(tx_res["run_id"], run_id)
            self.assertFalse(tx_res["writeback_executed"])
            self.assertEqual(tx_res["valid_translations"]["accepted_items"], 2)

            # Check with writeback_gate=allow still performs ZERO model calls and ZERO writeback.
            checked_manifest = {
                "_manifest_path": str(root / "check_manifest.json"),
                "last_check_report_path": str(root / "check_report.jsonl"),
                "last_quality_findings_path": str(root / "quality.jsonl"),
                "last_check_summary": {
                    "check_status": "ready_with_warnings",
                    "safety_level": "warn",
                    "valid_count": 2,
                    "failed_count": 0,
                    "files_checked": 1,
                    "writeback_gate": {"decision": "allow", "can_apply": True},
                    "quality_gate": {"has_warnings": True, "warning_count": 1, "blocker_count": 0, "acknowledged_count": 0},
                    "quality_findings_count": 1,
                    "quality_reason_counts": {"quality.punctuation": 1},
                },
            }
            with mock.patch.dict(os.environ, _clean_env(), clear=True):
                chk_res = run_project_check(
                    rc,
                    run_id=run_id,
                    status_fn=lambda _rid: {
                        "run_id": run_id,
                        "run_status": "completed",
                        "progress": {"items": {"accepted": 2, "expected": 2, "unresolved": 0}, "requests": {}},
                    },
                    check_fn=lambda _rid: checked_manifest,
                )
            self.assertEqual(chk_res["status"], "checked")
            self.assertFalse(chk_res["model_calls_dispatched"])
            self.assertFalse(chk_res["writeback_executed"])
            self.assertEqual(chk_res["valid_translations"]["valid_count"], 2)
            self.assertEqual(chk_res["check_conclusion"]["writeback_gate"]["decision"], "allow")
            self.assertFalse(chk_res["check_conclusion"]["writeback_executed"])
            self.assertEqual(chk_res["quality_warnings"]["quality_findings_count"], 1)
            self.assertEqual(chk_res["quality_warnings"]["warning_count"], 1)
            self.assertEqual(hash_directory_files(proj / "original" / "game"), orig_hashes)
            self.assertEqual(hash_directory_files(proj / "work" / "game" / "tl" / "schinese"), tl_hashes)

    def test_partial_failure_saves_run_id_and_allows_bound_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = _seed_renpy_project(
                root / "Game_Partial",
                tl_content='translate schinese start_0001:\n    # "Hello world."\n    ""\n',
            )
            cfg_path, keys_path = _make_cfg_and_keys(root)
            rc = prc.resolve_project_run_config(
                project_root=proj,
                isolation_root=root / "iso",
                base_config_path=cfg_path,
                api_keys_file=keys_path,
            )
            token = build_queue_client_token("job-p", "item-p")
            sync_runs_dir = Path(rc.isolation_paths["sync_runs_dir"])
            run_id, _ = _create_durable_store_with_state(
                sync_runs_dir,
                client_token=token,
                target_state="completed_with_errors",
            )
            with mock.patch.dict(os.environ, _clean_env(), clear=True):
                tx_res = run_project_translate(
                    rc,
                    client_token=token,
                    preflight_fn=lambda: _fake_preflight(2),
                )
            self.assertEqual(tx_res["status"], "partial_failure")
            self.assertEqual(tx_res["error_code"], QUEUE_TRANSLATE_PARTIAL_FAILURE)
            self.assertEqual(tx_res["run_id"], run_id)
            self.assertFalse(tx_res["model_calls_dispatched"])
            self.assertEqual(tx_res["valid_translations"]["accepted_items"], 1)

    def test_missing_tl_never_means_no_pending_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = _seed_renpy_project(root / "Game_Missing", tl_content="")
            (project / "work/game/tl/schinese/script.rpy").unlink()
            cfg, keys = _make_cfg_and_keys(root)
            rc = prc.resolve_project_run_config(
                project_root=project, isolation_root=root / "iso",
                base_config_path=cfg, api_keys_file=keys,
            )
            result = run_project_translate(
                rc, client_token="queue:j:i",
                preflight_fn=lambda: _fake_preflight(0, completion="confirmed"),
                start_fn=lambda *_: self.fail("unexpected dispatch"),
            )
            self.assertEqual(result["status"], "blocked")
            self.assertEqual(result["error_code"], "QUEUE_TEMPLATE_MISSING")
            self.assertFalse(result["model_calls_dispatched"])

    def test_large_queue_plan_has_room_for_every_root_and_bounded_retries(self):
        from types import SimpleNamespace
        from execution.queue_execution import size_queue_policy
        from execution.sync_retry_policy import ExecutorPolicy

        policy = ExecutorPolicy(max_actual_cost=5.0, max_estimated_cost=5.0)
        service = SimpleNamespace(default_policy=policy)
        size_queue_policy(service, 101)
        scaled = service.default_policy
        self.assertEqual(scaled.max_total_attempts_per_run, 101 * policy.max_attempts_per_root)
        self.assertGreaterEqual(scaled.max_elapsed_seconds, 101 * policy.attempt_timeout_seconds)
        self.assertEqual(scaled.max_actual_cost, 5.0)
        self.assertEqual(scaled.max_estimated_cost, 5.0)
        self.assertEqual(scaled.max_attempts_per_request, policy.max_attempts_per_request)

    def test_no_pending_work_skips_downstream_check_in_translate_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = _seed_renpy_project(
                root / "Game_NoWork",
                tl_content='translate schinese start_0001:\n    # "Hello world."\n    "你好。"\n',
            )
            cfg_path, keys_path = _make_cfg_and_keys(root)
            rc = prc.resolve_project_run_config(
                project_root=proj,
                isolation_root=root / "iso",
                base_config_path=cfg_path,
                api_keys_file=keys_path,
            )
            rc_path = prc.write_project_run_config(rc, root / "rc.json")
            start_called = False

            def _should_not_start(_t: str, _f: str) -> dict:
                nonlocal start_called
                start_called = True
                return {}

            res = run_project_translate(
                rc,
                client_token="queue:j:i",
                preflight_fn=lambda: _fake_preflight(0, completion="confirmed"),
                start_fn=_should_not_start,
            )
            self.assertFalse(start_called)
            self.assertEqual(res["readiness"], "no_translation_needed")

            store = QueueStore(root / "queue.sqlite3")
            job = store.create_job(
                QueueMode.TRANSLATE_ONLY,
                [{"project_id": "nw", "project_key": rc.project["project_key"], "project_root": rc.project["project_root"], "run_config_path": str(rc_path)}],
            )
            ran: list[str] = []

            class _Runner:
                def run(self, claim, *, on_spawn, on_heartbeat):
                    ran.append(claim["stage_name"])
                    on_spawn(100, 1.0, ["fake"], "")
                    return StageExecutionResult(status=AttemptStatus.SUCCEEDED, exit_code=0, result=res)

            final = QueueWorker(store, stage_runner=_Runner()).run_job(job["job_id"])
            self.assertEqual(ran, ["translate"])
            self.assertEqual(final["status"], JobStatus.COMPLETED.value)
            stages = {s["stage_name"]: s["status"] for s in final["items"][0]["stages"]}
            self.assertEqual(stages["check"], StageStatus.SKIPPED.value)

    def test_snapshot_and_freshness_mismatch_block_without_model_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = _seed_renpy_project(
                root / "Game_Drift",
                tl_content='translate schinese start_0001:\n    # "Hello world."\n    ""\n',
            )
            cfg_path, keys_path = _make_cfg_and_keys(root)
            rc = prc.resolve_project_run_config(
                project_root=proj,
                isolation_root=root / "iso",
                base_config_path=cfg_path,
                api_keys_file=keys_path,
            )
            # Case A: Source file changed before sync-start -> PROJECT_SNAPSHOT_CHANGED
            (proj / "work" / "game" / "script.rpy").write_text('label start:\n    "Changed."\n', encoding="utf-8")
            res_drift = run_project_translate(
                rc,
                client_token="queue:d:1",
                preflight_fn=lambda: _fake_preflight(1),
                start_fn=lambda _t, _f: self.fail("must not call start_fn"),
            )
            self.assertEqual(res_drift["status"], "blocked")
            self.assertEqual(res_drift["error_code"], prc.ERROR_SNAPSHOT_CHANGED)

            # Case B: Existing run reports freshness.resume_allowed=False -> SYNC_RUN_FRESHNESS_MISMATCH
            token = "queue:d:2"
            sync_runs_dir = Path(rc.isolation_paths["sync_runs_dir"])
            run_id, _ = _create_durable_store_with_state(
                sync_runs_dir,
                client_token=token,
                target_state="running_clean_pending",
            )
            res_stale = run_project_translate(
                rc,
                client_token=token,
                status_fn=lambda _rid: {
                    "run_id": run_id,
                    "run_status": "running",
                    "freshness": {"resume_allowed": False, "reasons": ["source_changed"]},
                    "progress": {"requests": {}, "items": {}},
                },
                resume_fn=lambda _rid: self.fail("must not call resume_fn"),
            )
            self.assertEqual(res_stale["status"], "blocked")
            self.assertEqual(res_stale["error_code"], "SYNC_RUN_FRESHNESS_MISMATCH")

    def test_outcome_unknown_blocks_without_automatic_redispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = _seed_renpy_project(
                root / "Game_Unknown",
                tl_content='translate schinese start_0001:\n    # "Hello world."\n    ""\n',
            )
            cfg_path, keys_path = _make_cfg_and_keys(root)
            rc = prc.resolve_project_run_config(
                project_root=proj,
                isolation_root=root / "iso",
                base_config_path=cfg_path,
                api_keys_file=keys_path,
            )
            token = "queue:u:1"
            sync_runs_dir = Path(rc.isolation_paths["sync_runs_dir"])
            run_id, _ = _create_durable_store_with_state(
                sync_runs_dir,
                client_token=token,
                target_state="outcome_unknown",
            )
            res = run_project_translate(
                rc,
                client_token=token,
                start_fn=lambda _t, _f: self.fail("must not re-start"),
                resume_fn=lambda _rid: self.fail("must not auto-resume unknown"),
            )
            self.assertEqual(res["status"], "outcome_unknown")
            self.assertEqual(res["error_code"], QUEUE_TRANSLATE_OUTCOME_UNKNOWN)
            self.assertEqual(res["run_id"], run_id)
            self.assertFalse(res["model_calls_dispatched"])

    def test_worker_recovery_before_and_after_run_id_persisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path, keys_path = _make_cfg_and_keys(root)

            # Case 1: Crash BEFORE run ID persisted on disk -> safely reset to pending, run once.
            proj1 = _seed_renpy_project(root / "Game_RecBefore", tl_content='translate schinese s1:\n    # "A"\n    ""\n')
            rc1 = prc.resolve_project_run_config(project_root=proj1, isolation_root=root / "iso", base_config_path=cfg_path, api_keys_file=keys_path)
            rc1_path = prc.write_project_run_config(rc1, root / "rc1.json")
            store1 = QueueStore(root / "q1.sqlite3")
            job1 = store1.create_job(QueueMode.TRANSLATE_ONLY, [{"project_id": "p1", "project_key": rc1.project["project_key"], "project_root": str(proj1), "run_config_path": str(rc1_path)}])
            store1.mark_job_running(job1["job_id"])
            c1 = store1.claim_next_stage(job1["job_id"], "dead-w")
            store1.mark_attempt_running(c1["attempt_id"], child_pid=999999, child_create_time=1.0)
            ran1: list[str] = []

            class _OkRunner:
                def run(self, claim, *, on_spawn, on_heartbeat):
                    ran1.append(claim["stage_name"])
                    on_spawn(1, 1.0, ["fake"], "")
                    return StageExecutionResult(status=AttemptStatus.SUCCEEDED, exit_code=0, run_id=sync_run_contracts.build_run_id(claim["client_token"]), result={"status": "completed"})

            final1 = QueueWorker(store1, stage_runner=_OkRunner(), pid_alive_fn=lambda _p, _c: False).run_job(job1["job_id"])
            self.assertEqual(final1["status"], JobStatus.COMPLETED.value)
            self.assertEqual(ran1, ["translate", "check"])

            # Case 2: Crash AFTER run ID persisted & completed (no result.json) -> adopts completed run, skips translate!
            proj2 = _seed_renpy_project(root / "Game_RecDone", tl_content='translate schinese s1:\n    # "B"\n    ""\n')
            rc2 = prc.resolve_project_run_config(project_root=proj2, isolation_root=root / "iso", base_config_path=cfg_path, api_keys_file=keys_path)
            rc2_path = prc.write_project_run_config(rc2, root / "rc2.json")
            store2 = QueueStore(root / "q2.sqlite3")
            job2 = store2.create_job(QueueMode.TRANSLATE_ONLY, [{"project_id": "p2", "project_key": rc2.project["project_key"], "project_root": str(proj2), "run_config_path": str(rc2_path)}])
            store2.mark_job_running(job2["job_id"])
            c2 = store2.claim_next_stage(job2["job_id"], "dead-w")
            store2.mark_attempt_running(c2["attempt_id"], child_pid=999999, child_create_time=1.0)
            run_id_2, _ = _create_durable_store_with_state(Path(rc2.isolation_paths["sync_runs_dir"]), client_token=c2["client_token"], target_state="completed")
            ran2: list[str] = []

            class _CheckOnlyRunner:
                def run(self, claim, *, on_spawn, on_heartbeat):
                    ran2.append(claim["stage_name"])
                    on_spawn(2, 1.0, ["fake"], "")
                    return StageExecutionResult(status=AttemptStatus.SUCCEEDED, exit_code=0, run_id=claim["active_run_id"], result={"status": "checked"})

            final2 = QueueWorker(store2, stage_runner=_CheckOnlyRunner(), pid_alive_fn=lambda _p, _c: False).run_job(job2["job_id"])
            self.assertEqual(final2["status"], JobStatus.COMPLETED.value)
            self.assertEqual(ran2, ["check"])
            self.assertEqual(final2["items"][0]["active_run_id"], run_id_2)

            # Case 3: Crash with clean pending req-2 on disk (no result.json, no run_id.json) -> discovers via client_token & resumes!
            proj3 = _seed_renpy_project(root / "Game_RecResume", tl_content='translate schinese s1:\n    # "C"\n    ""\n')
            rc3 = prc.resolve_project_run_config(project_root=proj3, isolation_root=root / "iso", base_config_path=cfg_path, api_keys_file=keys_path)
            rc3_path = prc.write_project_run_config(rc3, root / "rc3.json")
            store3 = QueueStore(root / "q3.sqlite3")
            job3 = store3.create_job(QueueMode.TRANSLATE_ONLY, [{"project_id": "p3", "project_key": rc3.project["project_key"], "project_root": str(proj3), "run_config_path": str(rc3_path)}])
            store3.mark_job_running(job3["job_id"])
            c3 = store3.claim_next_stage(job3["job_id"], "dead-w")
            store3.mark_attempt_running(c3["attempt_id"], child_pid=999999, child_create_time=1.0)
            sync_runs_3 = Path(rc3.isolation_paths["sync_runs_dir"])
            run_id_3, _ = _create_durable_store_with_state(sync_runs_3, client_token=c3["client_token"], target_state="running_clean_pending")
            resumed_reqs: list[str] = []

            class _ResumeRunner:
                def run(self, claim, *, on_spawn, on_heartbeat):
                    on_spawn(3, 1.0, ["fake"], "")
                    if claim["stage_name"] == "translate":
                        from execution.durable_sync_executor import ProviderOutcome

                        class _MatchingBackend:
                            def __init__(self) -> None:
                                self.sent: list[str] = []

                            def send(self, request, *, attempt, timeout_seconds):
                                self.sent.append(str(request["request_id"]))
                                return ProviderOutcome(
                                    accepted_items={eid: {"translation": "译"} for eid in request["expected_ids"]},
                                    usage_metadata={"total_tokens": 1},
                                )

                            def cancel(self, *, attempt):
                                return False

                        backend = _MatchingBackend()
                        service = SyncRunService(
                            sync_runs_3,
                            backend_factory=lambda _s: backend,
                            derived_builder_factory=lambda _s: child_builder,
                        )
                        snap = service.resume(claim["active_run_id"])
                        resumed_reqs.extend(backend.sent)
                        return StageExecutionResult(status=AttemptStatus.SUCCEEDED, exit_code=0, run_id=snap["run_id"], result={"status": "completed"})
                    return StageExecutionResult(status=AttemptStatus.SUCCEEDED, exit_code=0, run_id=claim["active_run_id"], result={"status": "checked"})

            rr = _ResumeRunner()
            final3 = QueueWorker(store3, stage_runner=rr, pid_alive_fn=lambda _p, _c: False).run_job(job3["job_id"])
            self.assertEqual(final3["status"], JobStatus.COMPLETED.value, final3["items"][0])
            self.assertEqual(final3["items"][0]["active_run_id"], run_id_3)
            # Only req-2 should have been sent on resume — req-1 was already succeeded!
            self.assertEqual(resumed_reqs, ["req-2"])

            # Case 4: Crash with in_flight request on disk -> blocks as OUTCOME_UNKNOWN, 0 duplicate calls!
            proj4 = _seed_renpy_project(root / "Game_RecInflight", tl_content='translate schinese s1:\n    # "D"\n    ""\n')
            rc4 = prc.resolve_project_run_config(project_root=proj4, isolation_root=root / "iso", base_config_path=cfg_path, api_keys_file=keys_path)
            rc4_path = prc.write_project_run_config(rc4, root / "rc4.json")
            store4 = QueueStore(root / "q4.sqlite3")
            job4 = store4.create_job(QueueMode.TRANSLATE_ONLY, [{"project_id": "p4", "project_key": rc4.project["project_key"], "project_root": str(proj4), "run_config_path": str(rc4_path)}])
            store4.mark_job_running(job4["job_id"])
            c4 = store4.claim_next_stage(job4["job_id"], "dead-w")
            store4.mark_attempt_running(c4["attempt_id"], child_pid=999999, child_create_time=1.0)
            run_id_4, _ = _create_durable_store_with_state(Path(rc4.isolation_paths["sync_runs_dir"]), client_token=c4["client_token"], target_state="running_in_flight")
            ran4: list[str] = []

            class _NoRunRunner:
                def run(self, claim, *, on_spawn, on_heartbeat):
                    ran4.append(claim["stage_name"])
                    return StageExecutionResult(status=AttemptStatus.SUCCEEDED, exit_code=0)

            final4 = QueueWorker(store4, stage_runner=_NoRunRunner(), pid_alive_fn=lambda _p, _c: False).run_job(job4["job_id"])
            self.assertEqual(ran4, [])
            self.assertEqual(final4["items"][0]["status"], ItemStatus.BLOCKED.value)
            self.assertEqual(final4["items"][0]["active_run_id"], run_id_4)
            self.assertEqual(final4["items"][0]["error_code"], QueueErrorCode.QUEUE_ATTEMPT_OUTCOME_UNKNOWN.value)

    def test_check_only_enforces_explicit_bound_run_id_and_detects_tl_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = _seed_renpy_project(root / "Game_C1", tl_content='translate schinese s1:\n    # "A"\n    ""\n')
            p2 = _seed_renpy_project(root / "Game_C2", tl_content='translate schinese s1:\n    # "B"\n    ""\n')
            cfg_path, keys_path = _make_cfg_and_keys(root)
            svc = QueueService(root / "queue.sqlite3")

            # Missing --bound-run-id or 'latest' rejected
            with self.assertRaises(QueueError) as err_missing:
                svc.create_job(mode=QueueMode.CHECK_ONLY, project_roots=[p1], base_config_path=cfg_path, api_keys_file=keys_path)
            self.assertEqual(err_missing.exception.code, QueueErrorCode.QUEUE_CHECK_RUN_ID_REQUIRED)

            with self.assertRaises(QueueError) as err_latest:
                svc.create_job(mode=QueueMode.CHECK_ONLY, project_roots=[p1], bound_run_ids=["latest"], base_config_path=cfg_path, api_keys_file=keys_path)
            self.assertEqual(err_latest.exception.code, QueueErrorCode.QUEUE_CHECK_RUN_ID_REQUIRED)

            rid1 = sync_run_contracts.build_run_id("c1")
            rid2 = sync_run_contracts.build_run_id("c2")
            job = svc.create_job(
                mode=QueueMode.CHECK_ONLY,
                project_roots=[p1, p2],
                bound_run_ids=[rid1, rid2],
                base_config_path=cfg_path,
                api_keys_file=keys_path,
            )
            self.assertEqual([it["bound_run_id"] for it in job["items"]], [rid1, rid2])

            # Check detects unexpected writeback mutation and blocks!
            rc1 = prc.load_project_run_config(job["items"][0]["run_config_path"])

            def _mutating_check(_rid: str) -> dict:
                (p1 / "work" / "game" / "tl" / "schinese" / "script.rpy").write_text("MUTATED\n", encoding="utf-8")
                return {"last_check_summary": {"check_status": "ready", "writeback_gate": {"decision": "allow"}}}

            res = run_project_check(
                rc1,
                run_id=rid1,
                status_fn=lambda _rid: {"run_id": rid1, "run_status": "completed", "progress": {}},
                check_fn=_mutating_check,
            )
            self.assertEqual(res["status"], "blocked")
            self.assertEqual(res["error_code"], QUEUE_CHECK_WRITEBACK_VIOLATION)


if __name__ == "__main__":
    unittest.main()
