"""CLI and doctor integration tests for MV compatibility investigation (#756)."""

from __future__ import annotations

from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import gemini_translate_batch as batch
import translator_runtime as runtime
from foundation import cli_contract
from tests.support.mv_compatibility_fixtures import (
    build_synthetic_mv_project,
    snapshot_tree,
)
from tests.support.mv_project import make_mv_project


class MvCompatibilityCliTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.tmp = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()

    def test_command_registered_and_strict_exit_codes(self):
        self.assertIn("mv-compatibility", batch.MACHINE_OUTPUT_COMMANDS)
        self.assertIn("mv-compatibility", batch.OFFLINE_BATCH_COMMANDS)

        game = self.tmp / "game"
        built = build_synthetic_mv_project(game, write_approved_window=True)
        before_tree = snapshot_tree(game)
        export_dir = self.tmp / "export-ok"

        # 1. Unknown without approved window -> exit 3 (EXIT_NEEDS_ACTION)
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = batch.main([
                "mv-compatibility",
                "--game-root", str(game),
                "--export-dir", str(export_dir),
                "--output", "json",
                "--strict-exit-codes",
            ])
        self.assertEqual(code, cli_contract.EXIT_NEEDS_ACTION)
        env = json.loads(buf.getvalue())
        self.assertTrue(env["ok"])
        self.assertEqual(env["status"], "unknown")
        self.assertTrue(Path(env["artifacts"]["draft_path"]).is_file())
        self.assertTrue(Path(env["artifacts"]["report_path"]).is_file())
        self.assertTrue(Path(env["artifacts"]["review_markdown_path"]).is_file())

        # 2. Refuses overwrite on second export to same directory.
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = batch.main([
                "mv-compatibility",
                "--game-root", str(game),
                "--export-dir", str(export_dir),
                "--output", "json",
                "--strict-exit-codes",
            ])
        self.assertEqual(code, cli_contract.EXIT_BLOCKED)
        self.assertEqual(json.loads(buf.getvalue())["error"]["code"], "MV_COMPATIBILITY_EXPORT_REFUSED")

        # 3. Verified with approved window -> exit 0
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = batch.main([
                "mv-compatibility",
                "--game-root", str(game),
                "--approved-window", str(built["approved_window_path"]),
                "--output", "json",
                "--strict-exit-codes",
            ])
        self.assertEqual(code, cli_contract.EXIT_OK)
        self.assertEqual(json.loads(buf.getvalue())["status"], "verified")

        # 4. Draft passed as --approved-window -> exit 4 (EXIT_BLOCKED)
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = batch.main([
                "mv-compatibility",
                "--game-root", str(game),
                "--approved-window", env["artifacts"]["draft_path"],
                "--output", "json",
                "--strict-exit-codes",
            ])
        self.assertEqual(code, cli_contract.EXIT_BLOCKED)
        self.assertEqual(
            json.loads(buf.getvalue())["result"]["approved_window"]["status"],
            "draft_rejected",
        )

        # 5. Material changed -> exit 3 (EXIT_NEEDS_ACTION)
        (game / "js/plugins/GALV_MessageStyles.js").write_bytes(b"// Modified marker.\n")
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = batch.main([
                "mv-compatibility",
                "--game-root", str(game),
                "--approved-window", str(built["approved_window_path"]),
                "--output", "json",
                "--strict-exit-codes",
            ])
        self.assertEqual(code, cli_contract.EXIT_NEEDS_ACTION)
        self.assertEqual(json.loads(buf.getvalue())["status"], "material_changed")

        # Original game was untouched during steps 1-4 (only step 5 mutated in test).
        self.assertNotEqual(snapshot_tree(game), before_tree)

    def test_works_under_renpy_config_and_refuses_draft_in_preflight_and_sync_start(self):
        cfg_file, config, _ = make_mv_project(self.tmp / "proj")
        source = Path(config["rpgmaker_mv"]["source_root"])
        before_source = snapshot_tree(source)
        export_dir = self.tmp / "draft-out"

        # Export a draft using the MV project config.
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = batch.main([
                "mv-compatibility",
                "--config-file", str(cfg_file),
                "--export-dir", str(export_dir),
                "--output", "json",
                "--strict-exit-codes",
            ])
        self.assertEqual(code, cli_contract.EXIT_OK)
        draft_path = json.loads(buf.getvalue())["artifacts"]["draft_path"]

        # Point config at the unapproved draft -> doctor blocks and no provider runs.
        bad_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        bad_cfg["rpgmaker_mv"]["support_window_file"] = draft_path
        cfg_file.write_text(json.dumps(bad_cfg), encoding="utf-8")

        self.stack.enter_context(mock.patch.object(runtime, "TRANSLATOR_CONFIG", str(cfg_file)))
        self.stack.enter_context(runtime.runtime_config_scope(
            reload_translator_settings=True, persist_corrected_game_root=False
        ))
        with mock.patch("execution.sync_request.run_sync_request") as provider_call:
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = batch.main(["doctor", "--output", "json", "--strict-exit-codes"])
            self.assertEqual(code, cli_contract.EXIT_BLOCKED)
            doc = json.loads(buf.getvalue())["result"]
            self.assertEqual(doc["engine_status"]["status"], "blocked")
            self.assertEqual(doc["mv_compatibility"]["compatibility_status"], "unsupported")
            self.assertEqual(doc["mv_compatibility"]["approved_window_status"], "draft_rejected")

            buf = io.StringIO()
            with redirect_stdout(buf):
                code = batch.main(["translate-preflight", "--strategy", "sync", "--output", "json", "--strict-exit-codes"])
            self.assertNotEqual(code, cli_contract.EXIT_OK)
            self.assertIn("cannot be used directly", buf.getvalue())

            buf = io.StringIO()
            with redirect_stdout(buf):
                code = batch.main(["sync-start", "--output", "json", "--strict-exit-codes"])
            self.assertNotEqual(code, cli_contract.EXIT_OK)
            self.assertIn("cannot be used directly", buf.getvalue())
            provider_call.assert_not_called()

        # Also works when config declares Ren'Py (onboarding another game).
        renpy_cfg = self.tmp / "renpy_config.json"
        renpy_cfg.write_text(json.dumps({"engine": "renpy"}), encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = batch.main([
                "mv-compatibility",
                "--config-file", str(renpy_cfg),
                "--game-root", str(source),
                "--output", "json",
            ])
        self.assertEqual(code, cli_contract.EXIT_OK)
        self.assertEqual(json.loads(buf.getvalue())["status"], "unknown")
        self.assertEqual(snapshot_tree(source), before_source)

    def test_doctor_surfaces_mv_compatibility_in_setup_required_with_mz_mix(self):
        game = self.tmp / "mixed-work"
        build_synthetic_mv_project(
            game,
            layout="www",
            extra_files={"js/rmmz_core.js": b"// Synthetic MZ core.\n"},
        )
        # 1. Omitted engine detects MZ first and blocks as engine_mismatch.
        cfg_file = self.tmp / "translator_config.json"
        cfg_file.write_text(json.dumps({"game_root": str(game)}), encoding="utf-8")
        before_cfg = cfg_file.read_bytes()

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = batch.main([
                "doctor",
                "--config-file", str(cfg_file),
                "--output", "json",
                "--strict-exit-codes",
            ])
        self.assertEqual(code, cli_contract.EXIT_BLOCKED)
        report = json.loads(buf.getvalue())["result"]
        self.assertEqual(report["mode"], "engine_mismatch")
        self.assertEqual(report["engine_status"]["issues"][0]["details"]["detected_engine"], "rpgmaker_mz")
        self.assertEqual(cfg_file.read_bytes(), before_cfg)

        # 2. Explicit engine=rpgmaker_mv enters mv_setup_required and reports mv_mz_mixed.
        cfg_file.write_text(
            json.dumps({"engine": "rpgmaker_mv", "game_root": str(game)}),
            encoding="utf-8",
        )
        before_mv_cfg = cfg_file.read_bytes()
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = batch.main([
                "doctor",
                "--config-file", str(cfg_file),
                "--output", "json",
                "--strict-exit-codes",
            ])
        self.assertEqual(code, cli_contract.EXIT_BLOCKED)
        report = json.loads(buf.getvalue())["result"]
        self.assertEqual(report["mode"], "mv_setup_required")
        self.assertEqual(report["mv_compatibility"]["compatibility_status"], "unsupported")
        self.assertTrue(report["mv_compatibility"]["mv_mz_mixed"])
        issue_codes = {item["code"] for item in report["engine_status"]["issues"]}
        self.assertIn("engine.mv.setup_required", issue_codes)
        self.assertIn("engine.mv.compatibility_unsupported", issue_codes)
        self.assertEqual(cfg_file.read_bytes(), before_mv_cfg)

    def test_cli_previous_report_detects_order_swap_and_case_collision(self):
        game = self.tmp / "order-cli"
        window_path = self.tmp / "order-approved.json"
        base_out = self.tmp / "order-base"
        build_synthetic_mv_project(
            game,
            plugins=[
                {"name": "FirstPlugin", "status": True, "parameters": {}},
                {"name": "SecondPlugin", "status": True, "parameters": {}},
                {"name": "DormantPlugin", "status": False, "parameters": {"note": "v1"}},
            ],
            write_approved_window=True,
            approved_window_path=window_path,
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = batch.main([
                "mv-compatibility",
                "--game-root", str(game),
                "--approved-window", str(window_path),
                "--export-dir", str(base_out),
                "--output", "json",
                "--strict-exit-codes",
            ])
        self.assertEqual(code, cli_contract.EXIT_OK)
        prev_report = json.loads(buf.getvalue())["artifacts"]["report_path"]

        # Swap enabled order and modify disabled entry.
        (game / "js/plugins.js").write_text(
            "var $plugins = "
            + json.dumps([
                {"name": "SecondPlugin", "status": True, "parameters": {}},
                {"name": "FirstPlugin", "status": True, "parameters": {}},
                {"name": "DormantPlugin", "status": False, "parameters": {"note": "v2"}},
            ])
            + ";\n",
            encoding="utf-8",
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = batch.main([
                "mv-compatibility",
                "--game-root", str(game),
                "--approved-window", str(window_path),
                "--previous-report", prev_report,
                "--output", "json",
                "--strict-exit-codes",
            ])
        self.assertEqual(code, cli_contract.EXIT_NEEDS_ACTION)
        env = json.loads(buf.getvalue())
        self.assertEqual(env["status"], "material_changed")
        self.assertTrue(env["result"]["previous_report_diff"]["enabled_order_changed"])
        self.assertEqual(
            env["result"]["previous_report_diff"]["disabled_entry_changes"][0]["name"],
            "DormantPlugin",
        )

        # Case-sensitivity collision returns EXIT_BLOCKED.
        (game / "js/plugins.js").write_text(
            "var $plugins = "
            + json.dumps([
                {"name": "FirstPlugin", "status": True, "parameters": {}},
                {"name": "firstplugin", "status": False, "parameters": {}},
            ])
            + ";\n",
            encoding="utf-8",
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = batch.main([
                "mv-compatibility",
                "--game-root", str(game),
                "--previous-report", prev_report,
                "--output", "json",
                "--strict-exit-codes",
            ])
        self.assertEqual(code, cli_contract.EXIT_BLOCKED)
        env = json.loads(buf.getvalue())
        self.assertEqual(env["status"], "unsupported")
        self.assertIn(
            "plugin.case_collision",
            {item["code"] for item in env["result"]["findings"]},
        )


if __name__ == "__main__":
    unittest.main()
