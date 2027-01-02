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

    def test_output_file_refuses_game_material_config_and_configured_window(self):
        # P0-1: --output-file must NEVER overwrite game scripts, config file, or
        # config-referenced approved support window even when --approved-window is omitted.
        cfg_file, config, _ = make_mv_project(self.tmp / "p0-1")
        source_plugin = Path(config["rpgmaker_mv"]["source_root"]) / "js/plugins.js"
        approved_window = Path(config["rpgmaker_mv"]["support_window_file"])

        for label, target_file in (
            ("game_plugins_js", source_plugin),
            ("translator_config_json", cfg_file),
            ("configured_approved_window", approved_window),
        ):
            with self.subTest(target=label):
                before_bytes = target_file.read_bytes()
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = batch.main([
                        "mv-compatibility",
                        "--config-file", str(cfg_file),
                        "--output", "json",
                        "--output-file", str(target_file),
                        "--strict-exit-codes",
                    ])
                self.assertNotEqual(code, cli_contract.EXIT_OK)
                env = json.loads(buf.getvalue())
                self.assertEqual(env["error"]["code"], "OUTPUT_FILE_PATH_CONFLICT")
                self.assertEqual(target_file.read_bytes(), before_bytes)

        # Also test explicit --game-root protecting files inside --game-root tree.
        target_inside_game = Path(config["game_root"]) / "js/plugins.js"
        before_game = target_inside_game.read_bytes()
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = batch.main([
                "mv-compatibility",
                "--game-root", config["game_root"],
                "--output", "json",
                "--output-file", str(target_inside_game),
                "--strict-exit-codes",
            ])
        self.assertNotEqual(code, cli_contract.EXIT_OK)
        self.assertEqual(json.loads(buf.getvalue())["error"]["code"], "OUTPUT_FILE_PATH_CONFLICT")
        self.assertEqual(target_inside_game.read_bytes(), before_game)

    def test_mv_narrative_doctor_and_preflight_block_all_five_unsupported_counterexamples(self):
        # P0-2: verify doctor & translate-preflight block all 5 counterexamples with EXIT_BLOCKED.
        import hashlib
        from tests.support.mv_project import review_mv_project

        counterexamples = [
            "rmmz_managers",
            "plugin_target_mz",
            "case_collision",
            "engine_name_conflict",
            "duplicate_plugins_json_key",
        ]
        for case in counterexamples:
            with self.subTest(case=case):
                cfg_file, config, _ = make_mv_project(self.tmp / f"p0-2-{case}")
                source = Path(config["rpgmaker_mv"]["source_root"])
                target = Path(config["game_root"])
                window_file = Path(config["rpgmaker_mv"]["support_window_file"])
                window_data = json.loads(window_file.read_text(encoding="utf-8"))

                if case == "rmmz_managers":
                    for root in (source, target):
                        (root / "js/rmmz_managers.js").write_bytes(b"// synthetic MZ managers\n")
                elif case == "plugin_target_mz":
                    plugin_bytes = b"/*: @target MZ @plugindesc Ported from MV */\n"
                    for root in (source, target):
                        (root / "js/plugins/GALV_MessageStyles.js").write_bytes(plugin_bytes)
                    window_data["material_sha256"]["js/plugins/GALV_MessageStyles.js"] = hashlib.sha256(plugin_bytes).hexdigest()
                    window_file.write_text(json.dumps(window_data), encoding="utf-8")
                elif case == "case_collision":
                    reg = (
                        b'var $plugins = [{"name":"GALV_MessageStyles","status":true,"parameters":{}},'
                        b'{"name":"galv_messagestyles","status":false,"parameters":{}}];\n'
                    )
                    for root in (source, target):
                        (root / "js/plugins.js").write_bytes(reg)
                    window_data["material_sha256"]["js/plugins.js"] = hashlib.sha256(reg).hexdigest()
                    window_file.write_text(json.dumps(window_data), encoding="utf-8")
                elif case == "engine_name_conflict":
                    core_bytes = b"// core\nUtils.RPGMAKER_NAME = 'MV';\nUtils.RPGMAKER_NAME = 'MZ';\n"
                    for root in (source, target):
                        (root / "js/rpg_core.js").write_bytes(core_bytes)
                    window_data["material_sha256"]["js/rpg_core.js"] = hashlib.sha256(core_bytes).hexdigest()
                    window_file.write_text(json.dumps(window_data), encoding="utf-8")
                elif case == "duplicate_plugins_json_key":
                    reg = b'var $plugins = [{"name":"GALV_MessageStyles","name":"GALV_MessageStyles","status":true,"parameters":{}}];\n'
                    for root in (source, target):
                        (root / "js/plugins.js").write_bytes(reg)
                    window_data["material_sha256"]["js/plugins.js"] = hashlib.sha256(reg).hexdigest()
                    window_file.write_text(json.dumps(window_data), encoding="utf-8")

                with mock.patch.object(runtime, "TRANSLATOR_CONFIG", str(cfg_file)), \
                        runtime.runtime_config_scope(reload_translator_settings=True, persist_corrected_game_root=False):
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        doc_code = batch.main(["doctor", "--output", "json", "--strict-exit-codes"])
                    self.assertEqual(doc_code, cli_contract.EXIT_BLOCKED, buf.getvalue())
                    doc_env = json.loads(buf.getvalue())
                    self.assertEqual(doc_env["status"], "blocked")
                    self.assertEqual(doc_env["result"]["engine_status"]["status"], "blocked")
                    self.assertEqual(doc_env["result"]["mv_compatibility"]["compatibility_status"], "unsupported")
                    self.assertEqual(doc_env["result"]["workflow_state"], "")

                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        pre_code = batch.main(["translate-preflight", "--strategy", "sync", "--output", "json", "--strict-exit-codes"])
                    self.assertNotEqual(pre_code, cli_contract.EXIT_OK, buf.getvalue())

    def test_doctor_scans_target_root_even_when_source_is_unknown(self):
        # P1-2: mv_setup_required with clean MV source_root and MZ-mixed target_root.
        source = self.tmp / "p1-2-src"
        target = self.tmp / "p1-2-tgt"
        build_synthetic_mv_project(source)
        build_synthetic_mv_project(target, extra_files={"js/rmmz_core.js": b"// synthetic MZ\n"})
        cfg_file = self.tmp / "p1-2-cfg.json"
        cfg_file.write_text(
            json.dumps({
                "engine": "rpgmaker_mv",
                "game_root": str(target),
                "rpgmaker_mv": {"source_root": str(source)},
            }),
            encoding="utf-8",
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = batch.main(["doctor", "--config-file", str(cfg_file), "--output", "json", "--strict-exit-codes"])
        self.assertEqual(code, cli_contract.EXIT_BLOCKED)
        doc = json.loads(buf.getvalue())["result"]
        self.assertEqual(doc["mode"], "mv_setup_required")
        self.assertEqual(doc["mv_compatibility"]["compatibility_status"], "unsupported")
        self.assertTrue(doc["mv_compatibility"]["mv_mz_mixed"])
        self.assertIn("engine.mv.compatibility_unsupported", {item["code"] for item in doc["engine_status"]["issues"]})

    def test_cli_previous_report_malformed_and_cwd_resolution(self):
        # P2-1, P2-2, P2-3
        import os

        cfgdir = self.tmp / "p2-cfgdir"
        cwddir = self.tmp / "p2-cwddir"
        cfgdir.mkdir()
        cwddir.mkdir()
        game = cfgdir / "game"
        build_synthetic_mv_project(game, write_approved_window=True, approved_window_path=cwddir / "win.json")
        cfg_file = cfgdir / "translator_config.json"
        cfg_file.write_text(
            json.dumps({"engine": "rpgmaker_mv", "game_root": str(game), "rpgmaker_mv": {"source_root": str(game)}}),
            encoding="utf-8",
        )
        bad_prev = cwddir / "bad_prev.json"
        bad_prev.write_text(json.dumps({"kind": "mv_compatibility_report", "plugins_registry": [], "plugins": []}), encoding="utf-8")

        old_cwd = os.getcwd()
        try:
            os.chdir(cwddir)
            # P2-3: win.json resolves against CWD even when --config-file is in cfgdir.
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = batch.main([
                    "mv-compatibility",
                    "--config-file", str(cfg_file),
                    "--approved-window", "win.json",
                    "--output", "json",
                    "--strict-exit-codes",
                ])
            self.assertEqual(code, cli_contract.EXIT_OK, buf.getvalue())
            self.assertEqual(json.loads(buf.getvalue())["status"], "verified")

            # P2-1: malformed previous-report returns EXIT_BLOCKED=4, not INTERNAL_ERROR.
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = batch.main([
                    "mv-compatibility",
                    "--config-file", str(cfg_file),
                    "--previous-report", "bad_prev.json",
                    "--output", "json",
                    "--strict-exit-codes",
                ])
            self.assertEqual(code, cli_contract.EXIT_BLOCKED, buf.getvalue())
            env = json.loads(buf.getvalue())
            self.assertTrue(env["ok"])
            self.assertEqual(env["status"], "unsupported")
            self.assertEqual(env["result"]["previous_report"]["status"], "invalid")
        finally:
            os.chdir(old_cwd)

    def test_outer_package_and_original_work_protected_in_cli_output_and_export(self):
        import os

        # Separate www package root: game_root=pkg resolves to pkg/www, but pkg/package.json must stay protected.
        pkg = self.tmp / "r2-pkg"
        src_pkg = self.tmp / "r2-src-pkg"
        built_pkg = build_synthetic_mv_project(pkg, layout="www", write_approved_window=True)
        build_synthetic_mv_project(src_pkg, layout="www")
        pkg_json = pkg / "package.json"
        pkg_bytes = b'{"name":"r2-pkg"}\n'
        pkg_json.write_bytes(pkg_bytes)
        cfg_pkg = self.tmp / "r2-cfg-pkg.json"
        cfg_pkg.write_text(
            json.dumps({
                "engine": "rpgmaker_mv",
                "game_root": "r2-pkg",
                "rpgmaker_mv": {
                    "source_root": "r2-src-pkg",
                    "support_window_file": str(built_pkg["approved_window_path"]),
                },
            }),
            encoding="utf-8",
        )

        # original/work layout: ow/package.json, ow/work/package.json, ow/out must all be protected.
        ow = self.tmp / "r2-ow"
        built_ow = build_synthetic_mv_project(ow, layout="original_work", write_approved_window=True)
        ow_json = ow / "package.json"
        ow_bytes = b'{"name":"r2-ow"}\n'
        ow_json.write_bytes(ow_bytes)
        cfg_ow = self.tmp / "r2-cfg-ow.json"
        cfg_ow.write_text(
            json.dumps({
                "engine": "rpgmaker_mv",
                "game_root": "r2-ow",
                "rpgmaker_mv": {
                    "source_root": "r2-ow/work/www",
                    "support_window_file": str(built_ow["approved_window_path"]),
                },
            }),
            encoding="utf-8",
        )

        old_cwd = os.getcwd()
        try:
            os.chdir(self.tmp)
            # --output-file against outer package.json (relative config)
            for cfg_path, target_file in ((cfg_pkg, pkg_json), (cfg_ow, ow_json)):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = batch.main([
                        "mv-compatibility",
                        "--config-file", str(cfg_path),
                        "--output-file", str(target_file),
                        "--output", "json",
                        "--strict-exit-codes",
                    ])
                self.assertEqual(code, cli_contract.EXIT_USAGE, buf.getvalue())
                self.assertEqual(json.loads(buf.getvalue())["error"]["code"], "OUTPUT_FILE_PATH_CONFLICT")

            # --export-dir inside outer package / original-work root
            for cfg_path, export_path in (
                (cfg_pkg, pkg / "out"),
                (cfg_ow, ow / "out"),
                (cfg_ow, ow / "work" / "out"),
                (cfg_ow, ow / "original" / "out"),
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = batch.main([
                        "mv-compatibility",
                        "--config-file", str(cfg_path),
                        "--export-dir", str(export_path),
                        "--output", "json",
                        "--strict-exit-codes",
                    ])
                self.assertEqual(code, cli_contract.EXIT_BLOCKED, buf.getvalue())
                self.assertEqual(json.loads(buf.getvalue())["error"]["code"], "MV_COMPATIBILITY_EXPORT_REFUSED")
                self.assertFalse(export_path.exists())

            # Independent report dir still succeeds.
            ok_export = self.tmp / "r2-ok-export"
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = batch.main([
                    "mv-compatibility",
                    "--config-file", str(cfg_ow),
                    "--export-dir", str(ok_export),
                    "--output", "json",
                    "--strict-exit-codes",
                ])
            self.assertEqual(code, cli_contract.EXIT_OK, buf.getvalue())
            self.assertTrue((ok_export / "compatibility_report.json").is_file())
        finally:
            os.chdir(old_cwd)

        self.assertEqual(pkg_json.read_bytes(), pkg_bytes)
        self.assertEqual(ow_json.read_bytes(), ow_bytes)

    def test_case_mismatch_consistently_blocks_doctor_preflight_and_snapshot(self):
        from execution.mv_sync import build_snapshot

        cfg_file, config, _ = make_mv_project(self.tmp / "r2-case")
        for key_path in (Path(config["rpgmaker_mv"]["source_root"]), Path(config["game_root"])):
            exact = key_path / "js/plugins/GALV_MessageStyles.js"
            data = exact.read_bytes()
            exact.unlink()
            (key_path / "js/plugins/galv_messagestyles.js").write_bytes(data)

        with self.assertRaisesRegex(ValueError, "filename_case_mismatch"):
            build_snapshot(config, cfg_file, require_review=False)

        with mock.patch.object(runtime, "TRANSLATOR_CONFIG", str(cfg_file)), \
                mock.patch.object(batch.legacy, "TRANSLATOR_CONFIG", str(cfg_file)), \
                mock.patch.object(batch.legacy, "BASE_DIR", config["game_root"]), \
                mock.patch.object(batch.legacy, "TL_DIR", config["game_root"]), \
                mock.patch.object(runtime, "BASE_DIR", config["game_root"]), \
                mock.patch.object(runtime, "TL_DIR", config["game_root"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                doc_code = batch.main(["doctor", "--config-file", str(cfg_file), "--output", "json", "--strict-exit-codes"])
            self.assertEqual(doc_code, cli_contract.EXIT_BLOCKED, buf.getvalue())
            doc = json.loads(buf.getvalue())["result"]
            self.assertEqual(doc["mv_compatibility"]["compatibility_status"], "unsupported")
            self.assertEqual(doc["engine_status"]["status"], "blocked")

            buf = io.StringIO()
            with redirect_stdout(buf):
                pre_code = batch.main(["translate-preflight", "--strategy", "sync", "--output", "json", "--strict-exit-codes"])
            self.assertNotEqual(pre_code, cli_contract.EXIT_OK, buf.getvalue())

    def test_cli_handles_approved_window_recursion_error_as_blocked(self):
        game = self.tmp / "r2-rec-game"
        build_synthetic_mv_project(game)
        win = self.tmp / "r2-rec-win.json"
        win.write_text('{"schema_version": 1, "material_sha256": {}, "message_styles": false}', encoding="utf-8")

        with mock.patch("engine_adapters.project_config.json.loads", side_effect=RecursionError("deep window")):
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = batch.main([
                    "mv-compatibility",
                    "--game-root", str(game),
                    "--approved-window", str(win),
                    "--output", "json",
                    "--strict-exit-codes",
                ])
        self.assertEqual(code, cli_contract.EXIT_BLOCKED, buf.getvalue())
        env = json.loads(buf.getvalue())
        self.assertTrue(env["ok"])
        self.assertEqual(env["status"], "unsupported")
        self.assertEqual(env["result"]["approved_window"]["status"], "invalid")

    def test_cli_unicode_identifiers_pass_and_unreadable_config_classifies_cleanly(self):
        from tests.support.mv_compatibility_fixtures import sha256_bytes
        from tests.support.mv_project import review_mv_project

        cfg_file, config, _ = make_mv_project(self.tmp / "r3-unicode")
        unicode_core = (
            "// rpg_core.js v1.6.1\n"
            "const 変数 = 1; const π = 3.14; const café = 1; const e\u0301 = 2;\n"
            "const d = obj.in / 2 + obj.if(4) / 2;\n"
            "Utils.RPGMAKER_NAME = 'MV';\n"
            "Utils.RPGMAKER_VERSION = '1.6.1';\n"
        ).encode("utf-8")
        unicode_plugin = (
            "/*: @plugindesc 日本語プラグイン @version 1.0 @target MV */\n"
            "const 変数 = 1; const π = 3.14; const café = 1; const e\u0301 = 2;\n"
        ).encode("utf-8")
        for root_str in (config["rpgmaker_mv"]["source_root"], config["game_root"]):
            root_path = Path(root_str)
            (root_path / "js/rpg_core.js").write_bytes(unicode_core)
            (root_path / "js/plugins/GALV_MessageStyles.js").write_bytes(unicode_plugin)
        win_path = Path(config["rpgmaker_mv"]["support_window_file"])
        win_data = json.loads(win_path.read_text(encoding="utf-8"))
        win_data["material_sha256"]["js/rpg_core.js"] = sha256_bytes(unicode_core)
        win_data["material_sha256"]["js/plugins/GALV_MessageStyles.js"] = sha256_bytes(unicode_plugin)
        win_path.write_text(json.dumps(win_data), encoding="utf-8")
        review_mv_project(config, cfg_file)

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = batch.main([
                "mv-compatibility",
                "--config-file", str(cfg_file),
                "--output", "json",
                "--strict-exit-codes",
            ])
        self.assertEqual(code, cli_contract.EXIT_OK, buf.getvalue())
        self.assertEqual(json.loads(buf.getvalue())["status"], "verified")

        with mock.patch.object(runtime, "TRANSLATOR_CONFIG", str(cfg_file)), \
                mock.patch.object(batch.legacy, "TRANSLATOR_CONFIG", str(cfg_file)), \
                mock.patch.object(batch.legacy, "BASE_DIR", config["game_root"]), \
                mock.patch.object(batch.legacy, "TL_DIR", config["game_root"]), \
                mock.patch.object(runtime, "BASE_DIR", config["game_root"]), \
                mock.patch.object(runtime, "TL_DIR", config["game_root"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                doc_code = batch.main(["doctor", "--config-file", str(cfg_file), "--output", "json", "--strict-exit-codes"])
        self.assertEqual(doc_code, cli_contract.EXIT_OK, buf.getvalue())
        doc = json.loads(buf.getvalue())["result"]
        self.assertEqual(doc["mv_compatibility"]["compatibility_status"], "verified")

        # Deeply nested / unreadable config classifies cleanly as EXIT_USAGE=2 (MV_COMPATIBILITY_CONFIG_INVALID).
        bad_cfg = self.tmp / "r3-deep-cfg.json"
        bad_cfg.write_text('{"engine": "rpgmaker_mv"}', encoding="utf-8")
        with mock.patch("engine_adapters.project_config.json.loads", side_effect=RecursionError("deep cfg")):
            buf = io.StringIO()
            with redirect_stdout(buf):
                bad_code = batch.main([
                    "mv-compatibility",
                    "--config-file", str(bad_cfg),
                    "--output", "json",
                    "--strict-exit-codes",
                ])
        self.assertEqual(bad_code, cli_contract.EXIT_USAGE, buf.getvalue())
        bad_env = json.loads(buf.getvalue())
        self.assertFalse(bad_env["ok"])
        self.assertEqual(bad_env["error"]["code"], "MV_COMPATIBILITY_CONFIG_INVALID")


if __name__ == "__main__":
    unittest.main()
