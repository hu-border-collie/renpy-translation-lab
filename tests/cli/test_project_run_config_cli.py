"""CLI contract tests for issue #717 isolated project run configuration."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from execution import games_registry
from foundation import cli_contract
import gemini_translate_batch as batch
import translator_runtime as runtime


def _seed_renpy_project(root: Path, *, version: str = "1.0.0", text: str = "Hello.", with_work: bool = True) -> Path:
    orig_game = root / "original" / "game"
    orig_game.mkdir(parents=True, exist_ok=True)
    (orig_game / "options.rpy").write_text(f'define config.version = "{version}"\n', encoding="utf-8")
    (orig_game / "script.rpy").write_text(f'label start:\n    "{text}"\n', encoding="utf-8")
    if with_work:
        work_game = root / "work" / "game"
        work_game.mkdir(parents=True, exist_ok=True)
        (work_game / "options.rpy").write_text(f'define config.version = "{version}"\n', encoding="utf-8")
        tl_dir = work_game / "tl" / "schinese"
        tl_dir.mkdir(parents=True, exist_ok=True)
        (tl_dir / "script.rpy").write_text(
            f'translate schinese start_0001:\n    # "{text}"\n    ""\n',
            encoding="utf-8",
        )
    return root


class ProjectRunConfigCliTests(unittest.TestCase):
    def test_project_run_config_write_and_verify_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            proj_a = _seed_renpy_project(ws / "Game_A", text="Alpha.")
            proj_b = _seed_renpy_project(ws / "Game_B", version="2.0.0", text="Beta.")
            reg = games_registry.empty_registry(ws)
            reg["projects"] = [
                {"id": "game_b", "name": "Game B", "path": "Game_B", "engine": "renpy", "in_renpy_pipeline": True}
            ]
            games_registry.save_registry(ws / games_registry.REGISTRY_FILENAME, reg)

            cfg_path = root / "translator_config.json"
            keys_path = root / "api_keys.json"
            cfg_path.write_text(
                json.dumps({"engine": "renpy", "game_root": str(proj_a / "work"), "workspace_root": str(ws)}),
                encoding="utf-8",
            )
            keys_path.write_text(json.dumps({"api_keys": ["AIzaSyCLI_SECRET_999"]}), encoding="utf-8")
            orig_bytes = cfg_path.read_bytes()
            out_path = root / "b.run_config.json"

            with (
                mock.patch.object(runtime, "TRANSLATOR_CONFIG", str(cfg_path)),
                mock.patch.object(runtime, "CONFIG_FILE", str(keys_path)),
            ):
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = batch.main(
                        [
                            "project-run-config",
                            "--project-id",
                            "game_b",
                            "--workspace",
                            str(ws),
                            "--isolation-root",
                            str(root / "iso"),
                            "--write",
                            str(out_path),
                            "--output",
                            "json",
                            "--strict-exit-codes",
                        ]
                    )
                self.assertEqual(code, 0)
                env = cli_contract.parse_result_envelope(stdout.getvalue())
                self.assertEqual(env["status"], "written")
                self.assertTrue(out_path.is_file())
                self.assertNotIn("AIzaSyCLI_SECRET_999", out_path.read_text(encoding="utf-8"))

                # verify succeeds
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = batch.main(
                        [
                            "project-run-config",
                            "--verify",
                            str(out_path),
                            "--output",
                            "json",
                            "--strict-exit-codes",
                        ]
                    )
                self.assertEqual(code, 0)
                ver = cli_contract.parse_result_envelope(stdout.getvalue())
                self.assertEqual(ver["status"], "verified")

                # verify fails after snapshot change
                (proj_b / "work" / "game" / "options.rpy").write_text(
                    'define config.version = "3.0.0"\n', encoding="utf-8"
                )
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = batch.main(
                        [
                            "project-run-config",
                            "--verify",
                            str(out_path),
                            "--output",
                            "json",
                            "--strict-exit-codes",
                        ]
                    )
                self.assertEqual(code, cli_contract.EXIT_BLOCKED)
                err = cli_contract.parse_result_envelope(stdout.getvalue())
                self.assertFalse(err["ok"])
                self.assertEqual(err["error"]["code"], "PROJECT_SNAPSHOT_CHANGED")

            self.assertEqual(cfg_path.read_bytes(), orig_bytes)

    def test_flag_conflicts_return_usage_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = _seed_renpy_project(root / "Game_A")
            cfg_path = root / "translator_config.json"
            cfg_path.write_text(
                json.dumps({"engine": "renpy", "game_root": str(proj / "work")}),
                encoding="utf-8",
            )
            with mock.patch.object(runtime, "TRANSLATOR_CONFIG", str(cfg_path)):
                cases = [
                    ["project-run-config", "--project-id", "a", "--project-root", str(proj), "--output", "json", "--strict-exit-codes"],
                    ["project-run-config", "--workspace", str(root), "--output", "json", "--strict-exit-codes"],
                    ["doctor", "--config-file", str(cfg_path), "--project-root", str(proj), "--output", "json", "--strict-exit-codes"],
                    ["doctor", "--run-config", str(root / "x.json"), "--project-root", str(proj), "--output", "json", "--strict-exit-codes"],
                ]
                for argv in cases:
                    with self.subTest(argv=argv):
                        stdout = io.StringIO()
                        with contextlib.redirect_stdout(stdout):
                            code = batch.main(argv)
                        self.assertEqual(code, cli_contract.EXIT_USAGE)
                        err = cli_contract.parse_result_envelope(stdout.getvalue())
                        self.assertEqual(err["error"]["code"], "PROJECT_TARGET_CONFLICT")

    def test_bootstrap_work_isolated_does_not_modify_global_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj_a = _seed_renpy_project(root / "Game_A", text="Alpha.")
            proj_b = _seed_renpy_project(root / "Game_B", text="Beta.", with_work=False)
            cfg_path = root / "translator_config.json"
            keys_path = root / "api_keys.json"
            cfg_path.write_text(
                json.dumps({"engine": "renpy", "game_root": str(proj_a / "work")}),
                encoding="utf-8",
            )
            keys_path.write_text(json.dumps({"api_keys": []}), encoding="utf-8")
            orig_bytes = cfg_path.read_bytes()

            with (
                mock.patch.object(runtime, "TRANSLATOR_CONFIG", str(cfg_path)),
                mock.patch.object(runtime, "CONFIG_FILE", str(keys_path)),
            ):
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = batch.main(["bootstrap-work", "--project-root", str(proj_b)])
                self.assertEqual(code, 0)

            self.assertTrue((proj_b / "work" / "game" / "script.rpy").is_file())
            self.assertEqual(cfg_path.read_bytes(), orig_bytes)

    def test_capabilities_and_schema_expose_project_run_config_and_target_flags(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = batch.main(["capabilities"])
        self.assertEqual(code, 0)
        caps = json.loads(stdout.getvalue())
        commands = {item["name"]: item for item in caps["commands"]}
        self.assertIn("project-run-config", commands)
        self.assertTrue(commands["project-run-config"]["machine_output"])

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = batch.main(["schema", "translate-preflight"])
        self.assertEqual(code, 0)
        schema = json.loads(stdout.getvalue())
        arg_names = {arg["name"] for arg in schema["arguments"]}
        self.assertTrue({"run_config", "project_id", "workspace", "project_root", "tl_subdir"}.issubset(arg_names))

        # Writeback commands must not expose isolated target selectors
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = batch.main(["schema", "apply"])
        self.assertEqual(code, 0)
        apply_args = {arg["name"] for arg in json.loads(stdout.getvalue())["arguments"]}
        self.assertFalse(apply_args & {"run_config", "project_id", "project_root"})


if __name__ == "__main__":
    unittest.main()
