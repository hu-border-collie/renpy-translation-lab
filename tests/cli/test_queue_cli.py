"""CLI contract tests for #718 persistent queue commands."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from foundation import cli_contract
import gemini_translate_batch as batch
import translator_runtime as runtime


def _seed_renpy_project(project_root: Path, *, text: str = "Hello.") -> Path:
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


class QueueCliTests(unittest.TestCase):
    def test_translate_only_budget_prices_real_isolated_plan_before_claim(self):
        from execution.queue_worker import QueueService, QueueWorker, SubprocessStageRunner
        from execution.queue_worker import StageExecutionResult, AttemptStatus

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "config.json"
            cfg.write_text('{"engine":"renpy"}', encoding="utf-8")
            keys = root / "keys.json"
            keys.write_text('{"api_keys":[]}', encoding="utf-8")
            service = QueueService(root / "queue.db")
            job = service.create_job(
                mode="translate_only", project_roots=[_seed_renpy_project(root / "Game_Test")],
                isolation_root=root / "iso", base_config_path=cfg, api_keys_file=keys,
                options={"budget_usd": 1},
            )
            runner = SubprocessStageRunner(service.store.db_path)
            with mock.patch.object(runner, "run", return_value=StageExecutionResult(
                status=AttemptStatus.BLOCKED, error_code="TEST_NO_PROVIDER",
            )) as dispatch:
                QueueWorker(service.store, stage_runner=runner).run_job(job["job_id"])
            dispatch.assert_called_once()
            self.assertEqual(dispatch.call_args.args[0]["remaining_usd"], 1)


    def _run_json(self, argv: list[str]) -> tuple[int, dict]:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = batch.main(argv)
        return code, cli_contract.parse_result_envelope(stdout.getvalue())

    def test_queue_cli_works_even_when_global_config_is_mv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "queue" / "queue.sqlite3"
            iso_root = root / "iso"
            proj_1 = _seed_renpy_project(root / "Game_One", text="One.")
            proj_2 = _seed_renpy_project(root / "Game_Two", text="Two.")

            mv_cfg = root / "translator_config.json"
            mv_keys = root / "api_keys.json"
            mv_cfg.write_text(
                json.dumps({"engine": "rpgmaker_mv", "game_root": str(root / "fake_mv")}),
                encoding="utf-8",
            )
            mv_keys.write_text(json.dumps({"api_keys": []}), encoding="utf-8")
            orig_bytes = mv_cfg.read_bytes()

            with (
                mock.patch.object(runtime, "TRANSLATOR_CONFIG", str(mv_cfg)),
                mock.patch.object(runtime, "CONFIG_FILE", str(mv_keys)),
            ):
                code, created = self._run_json(
                    [
                        "queue-create",
                        "--mode",
                        "prepare_only",
                        "--project-root",
                        str(proj_1),
                        "--project-root",
                        str(proj_2),
                        "--isolation-root",
                        str(iso_root),
                        "--queue-db",
                        str(db_path),
                        "--output",
                        "json",
                        "--strict-exit-codes",
                    ]
                )
                self.assertEqual(code, 0, created)
                job_id = created["result"]["job_id"]
                item_1, item_2 = created["result"]["items"]

                # Reorder item_2 ahead of item_1
                code, reordered = self._run_json(
                    [
                        "queue-reorder",
                        job_id,
                        "--item-id",
                        item_2["item_id"],
                        "--item-id",
                        item_1["item_id"],
                        "--queue-db",
                        str(db_path),
                        "--output",
                        "json",
                    ]
                )
                self.assertEqual(code, 0)
                self.assertEqual(reordered["result"]["items"][0]["item_id"], item_2["item_id"])

                # Skip item_1
                code, skipped = self._run_json(
                    [
                        "queue-skip",
                        job_id,
                        item_1["item_id"],
                        "--reason",
                        "skip_test",
                        "--queue-db",
                        str(db_path),
                        "--output",
                        "json",
                    ]
                )
                self.assertEqual(code, 0)
                self.assertEqual(skipped["result"]["counts"]["skipped"], 1)

                # Pause -> Resume -> Start foreground
                code, paused = self._run_json(
                    ["queue-pause", job_id, "--queue-db", str(db_path), "--output", "json"]
                )
                self.assertEqual(code, 0)
                self.assertEqual(paused["result"]["status"], "paused")

                code, resumed = self._run_json(
                    ["queue-resume", job_id, "--queue-db", str(db_path), "--output", "json"]
                )
                self.assertEqual(code, 0)
                self.assertEqual(resumed["result"]["status"], "pending")

                code, started = self._run_json(
                    [
                        "queue-start",
                        job_id,
                        "--foreground",
                        "--queue-db",
                        str(db_path),
                        "--output",
                        "json",
                    ]
                )
                self.assertEqual(code, 0, started)
                self.assertEqual(started["result"]["status"], "completed")
                self.assertEqual(started["result"]["counts"]["succeeded"], 1)
                self.assertEqual(started["result"]["counts"]["skipped"], 1)

                # Status listing works without job_id
                code, listing = self._run_json(
                    ["queue-status", "--queue-db", str(db_path), "--output", "json"]
                )
                self.assertEqual(code, 0)
                self.assertEqual(len(listing["result"]["jobs"]), 1)

            self.assertEqual(mv_cfg.read_bytes(), orig_bytes)

    def test_capabilities_expose_all_queue_commands_without_writeback(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = batch.main(["capabilities"])
        self.assertEqual(code, 0)
        caps = {c["name"]: c for c in json.loads(stdout.getvalue())["commands"]}
        expected = {
            "queue-create",
            "queue-prepare",
            "queue-translate",
            "queue-check",
            "queue-start",
            "queue-status",
            "queue-pause",
            "queue-resume",
            "queue-stop",
            "queue-reorder",
            "queue-skip",
            "queue-retry",
        }
        self.assertTrue(expected.issubset(caps.keys()))
        for name in expected:
            self.assertTrue(caps[name]["machine_output"])

    def test_queue_check_only_refuses_missing_and_latest_bound_run_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = _seed_renpy_project(root / "Game_CheckCli", text="Hello Check.")
            cfg_path = root / "translator_config.json"
            cfg_path.write_text(json.dumps({"engine": "renpy", "game_root": str(root / "other")}), encoding="utf-8")
            keys_path = root / "api_keys.json"
            keys_path.write_text(json.dumps({"api_keys": []}), encoding="utf-8")
            db_path = root / "queue.sqlite3"
            with (
                mock.patch.object(runtime, "TRANSLATOR_CONFIG", str(cfg_path)),
                mock.patch.object(runtime, "CONFIG_FILE", str(keys_path)),
            ):
                code, env = self._run_json(
                    ["queue-create", "--mode", "check_only", "--project-root", str(proj), "--queue-db", str(db_path), "--output", "json"]
                )
                self.assertNotEqual(code, 0)
                self.assertEqual(env["error"]["code"], "QUEUE_CHECK_RUN_ID_REQUIRED")

                code_lat, env_lat = self._run_json(
                    ["queue-create", "--mode", "check_only", "--project-root", str(proj), "--bound-run-id", "latest", "--queue-db", str(db_path), "--output", "json"]
                )
                self.assertNotEqual(code_lat, 0)
                self.assertEqual(env_lat["error"]["code"], "QUEUE_CHECK_RUN_ID_REQUIRED")

                chk_code, chk_env = self._run_json(
                    ["queue-check", "--project-root", str(proj), "--run-id", "latest", "--output", "json"]
                )
                self.assertNotEqual(chk_code, 0)
                self.assertEqual(chk_env["error"]["code"], "QUEUE_CHECK_RUN_ID_REQUIRED")

    def test_queue_prepare_cli_and_mutual_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = _seed_renpy_project(root / "Game_PrepCli", text="Hello CLI.")
            cfg_path = root / "translator_config.json"
            cfg_path.write_text(
                json.dumps({"engine": "renpy", "game_root": str(root / "other"), "prepare": {"refresh_existing_template": False}}),
                encoding="utf-8",
            )
            keys_path = root / "api_keys.json"
            keys_path.write_text(json.dumps({"api_keys": []}), encoding="utf-8")

            with (
                mock.patch.object(runtime, "TRANSLATOR_CONFIG", str(cfg_path)),
                mock.patch.object(runtime, "CONFIG_FILE", str(keys_path)),
            ):
                code, env = self._run_json(
                    [
                        "queue-prepare",
                        "--project-root",
                        str(proj),
                        "--local-only",
                        "--template-protection",
                        "isolate",
                        "--output",
                        "json",
                    ]
                )
                self.assertEqual(code, 0, env)
                self.assertEqual(env["status"], "ready")
                self.assertTrue(env["result"]["billing_summary"]["zero_billable_calls"])

                bad_code, bad_env = self._run_json(
                    [
                        "queue-prepare",
                        "--project-root",
                        str(proj),
                        "--local-only",
                        "--allow-billable-context",
                        "--output",
                        "json",
                    ]
                )
                self.assertNotEqual(bad_code, 0)
                self.assertEqual(bad_env["error"]["code"], "QUEUE_INVALID_ARGUMENT")

    def test_queue_create_model_budget_status_overview_and_profile_forwarding(self):
        from execution.queue_worker import SubprocessStageRunner

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "queue.sqlite3"
            proj = _seed_renpy_project(root / "Game_Opts", text="Hello Opts.")
            cfg_path = root / "translator_config.json"
            cfg_path.write_text(json.dumps({"engine": "renpy", "game_root": str(root / "other")}), encoding="utf-8")
            keys_path = root / "api_keys.json"
            keys_path.write_text(json.dumps({"api_keys": []}), encoding="utf-8")

            with (
                mock.patch.object(runtime, "TRANSLATOR_CONFIG", str(cfg_path)),
                mock.patch.object(runtime, "CONFIG_FILE", str(keys_path)),
            ):
                for bad_budget in ("0", "-1.5"):
                    code, env = self._run_json(
                        [
                            "queue-create",
                            "--mode",
                            "prepare_and_translate",
                            "--project-root",
                            str(proj),
                            "--max-cost",
                            bad_budget,
                            "--queue-db",
                            str(db_path),
                            "--output",
                            "json",
                        ]
                    )
                    self.assertNotEqual(code, 0)
                    self.assertEqual(env["error"]["code"], "QUEUE_INVALID_ARGUMENT")

                code, created = self._run_json(
                    [
                        "queue-create",
                        "--mode",
                        "prepare_and_translate",
                        "--project-root",
                        str(proj),
                        "--model",
                        "gemini-fast",
                        "--max-cost",
                        "4.25",
                        "--queue-db",
                        str(db_path),
                        "--output",
                        "json",
                    ]
                )
                self.assertEqual(code, 0, created)
                opts = created["result"]["options"]
                self.assertEqual(opts["model_override"], "gemini-fast")
                self.assertAlmostEqual(opts["budget_usd"], 4.25)

                job_id = created["result"]["job_id"]
                item = created["result"]["items"][0]
                code, status_env = self._run_json(
                    ["queue-status", job_id, "--queue-db", str(db_path), "--output", "json"]
                )
                self.assertEqual(code, 0, status_env)
                res = status_env["result"]
                self.assertFalse(res["has_writeback_action"])
                self.assertIn("allowed_actions", res)
                self.assertTrue(res["allowed_actions"]["start"])
                self.assertIn("overview", res)
                self.assertFalse(res["overview"]["has_writeback_action"])
                self.assertEqual(res["overview"]["model_override"], "gemini-fast")
                self.assertIsNone(res["overview"]["totals"]["actual_cost_usd"])
                self.assertEqual(res["overview"]["totals"]["actual_cost_display"], "未知")

                runner = SubprocessStageRunner(db_path)
                cmd, args = runner._build_command(
                    {
                        "job_id": job_id,
                        "item_id": item["item_id"],
                        "stage_name": "translate",
                        "run_config_path": item["run_config_path"],
                        "options": opts,
                    },
                    root / "result.json",
                )
                self.assertEqual(cmd, "queue-translate")
                self.assertIn("--profile", args)
                self.assertEqual(args[args.index("--profile") + 1], "gemini-fast")

                # P6: queue-retry requires --ack-unknown-billing for outcome_unknown items.
                from execution.queue_contracts import AttemptStatus
                from execution.queue_store import QueueStore

                store = QueueStore(db_path)
                store.mark_job_running(job_id)
                claim = store.claim_next_stage(job_id, "cli-test-worker")
                assert claim is not None
                store.settle_attempt_budget(
                    job_id,
                    item["item_id"],
                    claim["stage_name"],
                    claim["attempt_id"],
                    [{"category": "translation", "status": "outcome_unknown", "evidence": {"error_code": "TIMEOUT"}}],
                )
                store.complete_attempt(
                    claim["attempt_id"],
                    status=AttemptStatus.OUTCOME_UNKNOWN,
                    error_code="QUEUE_TRANSLATE_OUTCOME_UNKNOWN",
                    error_message="timeout",
                )

                deny_code, deny_env = self._run_json(
                    ["queue-retry", job_id, "--item-id", item["item_id"], "--queue-db", str(db_path), "--output", "json"]
                )
                self.assertNotEqual(deny_code, 0)
                self.assertEqual(deny_env["error"]["code"], "QUEUE_OUTCOME_UNKNOWN_ACK_REQUIRED")

                ok_code, ok_env = self._run_json(
                    ["queue-retry", job_id, "--item-id", item["item_id"], "--ack-unknown-billing", "--queue-db", str(db_path), "--output", "json"]
                )
                self.assertEqual(ok_code, 0, ok_env)
                self.assertEqual(ok_env["result"]["items"][0]["status"], "pending")


if __name__ == "__main__":
    unittest.main()
