"""Tests for issue #717: isolated per-project Ren'Py run configuration."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from execution import games_registry, project_run_config as prc
from foundation import cli_contract
import gemini_translate_batch as batch
from providers.sync_model_backend import SyncGenerationResult
import translator_runtime as runtime


def _make_renpy_project(
    project_root: Path,
    *,
    version: str = "1.0.0",
    dialogue_text: str = "Hello world from fixture.",
    tl_subdir: str = "game/tl/schinese",
    include_work: bool = True,
    glossary: dict | None = None,
    macro_text: str = "",
) -> Path:
    """Create a minimal original Ren'Py project tree and return project_root."""
    orig_game = project_root / "original" / "game"
    orig_game.mkdir(parents=True, exist_ok=True)
    (orig_game / "options.rpy").write_text(
        f'define config.version = "{version}"\n',
        encoding="utf-8",
    )
    (orig_game / "script.rpy").write_text(
        f'label start:\n    "{dialogue_text}"\n',
        encoding="utf-8",
    )
    if include_work:
        work = project_root / "work"
        work_game = work / "game"
        work_game.mkdir(parents=True, exist_ok=True)
        (work_game / "options.rpy").write_text(
            f'define config.version = "{version}"\n',
            encoding="utf-8",
        )
        tl_dir = work / Path(tl_subdir)
        tl_dir.mkdir(parents=True, exist_ok=True)
        (tl_dir / "script.rpy").write_text(
            "\n".join(
                [
                    "translate schinese start_0001:",
                    f'    # "{dialogue_text}"',
                    '    ""',
                    "",
                ]
            ),
            encoding="utf-8",
        )
        if glossary is not None:
            (work / "glossary.json").write_text(
                json.dumps(glossary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        if macro_text:
            (work / "macro_setting.md").write_text(macro_text, encoding="utf-8")
    return project_root


def _make_global_config(
    config_dir: Path,
    *,
    global_game_root: Path,
    workspace_root: Path | None = None,
    api_key_secret: str = "AIzaSyFAKE_SECRET_DO_NOT_LEAK_1234567890",
    extra: dict | None = None,
) -> tuple[Path, Path, bytes]:
    """Create isolated global translator_config.json and api_keys.json fixtures."""
    config_dir.mkdir(parents=True, exist_ok=True)
    keys_path = config_dir / "api_keys.json"
    keys_path.write_text(
        json.dumps({"api_keys": [api_key_secret]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    cfg: dict = {
        "engine": "renpy",
        "game_root": str(global_game_root),
        "tl_subdir": "game/tl/schinese",
        "glossary_file": str(global_game_root / "glossary.json"),
        "context_storage": {
            "location": "tool",
            "game_dir_name": "translation_context",
        },
        "rotation": {"api_key": {"enabled": True}, "model": {"enabled": False}},
        "prepare": {
            "enabled": False,
            "source_game_dir": str(global_game_root.parent / "original" / "game"),
        },
        "sync": {
            "backend": "gemini",
            "model": "gemini-3.1-flash-lite",
            "macro_setting_file": str(global_game_root / "macro_setting.md"),
            "rag": {"enabled": False, "store_dir": str(global_game_root / "foreign_rag")},
            "source_index": {"enabled": False, "store_dir": str(global_game_root / "foreign_idx")},
            "story_memory": {"enabled": False, "graph_file": str(global_game_root / "foreign_graph.json")},
        },
        "batch": {
            "model": "gemini-3.1-flash-lite",
            "macro_setting_file": str(global_game_root / "macro_setting.md"),
            "rag": {"enabled": False, "store_dir": str(global_game_root / "foreign_rag")},
            "source_index": {"enabled": False, "store_dir": str(global_game_root / "foreign_idx")},
            "story_memory": {"enabled": False, "graph_file": str(global_game_root / "foreign_graph.json")},
            "project_analysis": {"enabled": False, "store_dir": str(global_game_root / "foreign_pa")},
        },
    }
    if workspace_root is not None:
        cfg["workspace_root"] = str(workspace_root)
    if extra:
        cfg.update(extra)
    cfg_path = config_dir / "translator_config.json"
    cfg_bytes = (json.dumps(cfg, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    cfg_path.write_bytes(cfg_bytes)
    return cfg_path, keys_path, cfg_bytes


def _write_registry(workspace_root: Path, projects: list[dict]) -> Path:
    reg = games_registry.empty_registry(workspace_root)
    reg["projects"] = projects
    reg_path = workspace_root / games_registry.REGISTRY_FILENAME
    games_registry.save_registry(reg_path, reg)
    return reg_path


class ProjectRunConfigCoreTests(unittest.TestCase):
    def test_canonical_project_key_distinguishes_same_named_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "group_one" / "SameGame"
            b = Path(tmp) / "group_two" / "SameGame"
            a.mkdir(parents=True)
            b.mkdir(parents=True)
            key_a = prc.canonical_project_key(a, "SameGame")
            key_b = prc.canonical_project_key(b, "SameGame")
            self.assertNotEqual(key_a, key_b)
            self.assertEqual(key_a, prc.canonical_project_key(a, "SameGame"))

    def test_assert_no_inline_secrets_allows_refs_and_rotation_policy(self):
        safe_payload = {
            "rotation": {"api_key": {"enabled": True}},
            "credentials": {
                "api_keys_file": "/path/to/api_keys.json",
                "provider_refs": {
                    "gemini": {"kind": "api_keys_json", "slot": "api_keys"},
                    "custom": {"kind": "env", "env_name": "CUSTOM_API_KEY"},
                },
            },
            "sync": {"rag": {"embedding_api_key_env": "MY_EMB_KEY"}},
            "api_keys": [],
        }
        prc.assert_no_inline_secrets(safe_payload)

        for bad in (
            {"api_key": "sk-live-secret"},
            {"api_keys": ["AIzaSySecret"]},
            {"nested": {"access_token": "tok-123"}},
            {"nested": {"password": "pw"}},
            {"nested": {"secret_key": "s"}},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(prc.ProjectRunConfigError) as ctx:
                    prc.assert_no_inline_secrets(bad)
                self.assertEqual(ctx.exception.code, prc.ERROR_RUN_CONFIG_INVALID)

    def test_credential_refs_never_contain_secret_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj_a = _make_renpy_project(root / "Game_A", dialogue_text="Alpha line.")
            proj_b = _make_renpy_project(root / "Game_B", dialogue_text="Beta line.")
            secret = "AIzaSySUPER_SECRET_TOKEN_987654321"
            cfg_path, keys_path, _ = _make_global_config(
                root / "config",
                global_game_root=proj_a / "work",
                api_key_secret=secret,
            )
            run_cfg = prc.resolve_project_run_config(
                project_root=proj_b,
                isolation_root=root / "iso",
                base_config_path=cfg_path,
                api_keys_file=keys_path,
            )
            serialized = json.dumps(run_cfg.to_dict(), ensure_ascii=False)
            materialized = json.dumps(
                prc.materialize_isolated_translator_config(run_cfg),
                ensure_ascii=False,
            )
            self.assertNotIn(secret, serialized)
            self.assertNotIn(secret, materialized)
            self.assertEqual(
                run_cfg.credentials["api_keys_file"],
                prc.canonical_abs_path(keys_path),
            )
            self.assertIn("sync:gemini", run_cfg.credentials["provider_refs"])

    def test_global_a_target_b_isolation_and_non_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "ws"
            proj_a = _make_renpy_project(
                workspace / "Game_A",
                version="1.0",
                dialogue_text="Alpha unique dialogue.",
                glossary={"non_translatable_exact": ["AlphaOnlyToken"]},
                macro_text="STYLE ALPHA",
            )
            proj_b = _make_renpy_project(
                workspace / "Game_B",
                version="2.0",
                dialogue_text="BetaOnlyToken",
                glossary={"non_translatable_exact": ["BetaOnlyToken"]},
                macro_text="STYLE BETA",
            )
            _write_registry(
                workspace,
                [
                    {
                        "id": "game_a",
                        "name": "Game A",
                        "path": "Game_A",
                        "engine": "renpy",
                        "in_renpy_pipeline": True,
                        "version": "1.0",
                    },
                    {
                        "id": "game_b",
                        "name": "Game B",
                        "path": "Game_B",
                        "engine": "renpy",
                        "in_renpy_pipeline": True,
                        "version": "2.0",
                    },
                ],
            )
            cfg_path, keys_path, orig_cfg_bytes = _make_global_config(
                root / "cfg",
                global_game_root=proj_a / "work",
                workspace_root=workspace,
            )
            b_tl_before = (proj_b / "work" / "game" / "tl" / "schinese" / "script.rpy").read_bytes()
            a_tl_before = (proj_a / "work" / "game" / "tl" / "schinese" / "script.rpy").read_bytes()

            run_cfg_path = root / "saved_b.json"
            b_cfg = prc.resolve_project_run_config(
                project_id="game_b",
                workspace=workspace,
                isolation_root=root / "iso",
                base_config_path=cfg_path,
                api_keys_file=keys_path,
            )
            prc.write_project_run_config(b_cfg, run_cfg_path)

            # Assert assets were re-homed to B, never inheriting A's paths
            self.assertEqual(
                Path(b_cfg.assets["glossary_file"]),
                (proj_b / "work" / "glossary.json").resolve(),
            )
            self.assertEqual(
                Path(b_cfg.assets["sync_macro_setting_file"]),
                (proj_b / "work" / "macro_setting.md").resolve(),
            )
            self.assertNotIn("foreign_rag", b_cfg.isolation_paths["rag_store_dir"])
            self.assertNotIn("foreign_idx", b_cfg.isolation_paths["source_index_store_dir"])

            with (
                mock.patch.object(runtime, "TRANSLATOR_CONFIG", str(cfg_path)),
                mock.patch.object(runtime, "CONFIG_FILE", str(keys_path)),
                mock.patch.object(prc, "_default_isolation_root", return_value=root / "iso"),
                mock.patch.dict(
                    os.environ,
                    {
                        "GAME_ROOT": str(proj_a / "work"),
                        "SA_GAME_ROOT": str(proj_a / "work"),
                    },
                    clear=False,
                ),
            ):
                # 1) doctor via --run-config
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    exit_code = batch.main(
                        ["doctor", "--run-config", str(run_cfg_path), "--output", "json"]
                    )
                self.assertEqual(exit_code, 0)
                env = cli_contract.parse_result_envelope(stdout.getvalue())
                self.assertTrue(env["ok"])
                self.assertEqual(
                    Path(env["result"]["base_dir"]).resolve(),
                    (proj_b / "work").resolve(),
                )
                self.assertEqual(
                    env["result"]["isolated_project"]["project_id"],
                    "game_b",
                )
                self.assertEqual(
                    Path(env["result"]["project_assets"]["glossary_file"]).resolve(),
                    (proj_b / "work" / "glossary.json").resolve(),
                )

                # 2) translate-preflight via --project-id (glossary filters out BetaOnlyToken)
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    exit_code = batch.main(
                        [
                            "translate-preflight",
                            "--project-id",
                            "game_b",
                            "--workspace",
                            str(workspace),
                            "--strategy",
                            "sync",
                            "--output",
                            "json",
                        ]
                    )
                self.assertEqual(exit_code, 0)
                env = cli_contract.parse_result_envelope(stdout.getvalue())
                self.assertTrue(env["ok"])
                self.assertEqual(
                    Path(env["result"]["project"]["root"]).resolve(),
                    (proj_b / "work").resolve(),
                )
                self.assertEqual(env["result"]["counts"]["pending_items"], 0)
                self.assertEqual(env["result"]["isolated_project"]["project_id"], "game_b")

            # Global config and both games' scripts remain byte-for-byte unchanged
            self.assertEqual(cfg_path.read_bytes(), orig_cfg_bytes)
            self.assertEqual(
                (proj_b / "work" / "game" / "tl" / "schinese" / "script.rpy").read_bytes(),
                b_tl_before,
            )
            self.assertEqual(
                (proj_a / "work" / "game" / "tl" / "schinese" / "script.rpy").read_bytes(),
                a_tl_before,
            )

    def test_durable_sync_and_check_stay_isolated_in_project_b(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj_a = _make_renpy_project(root / "Game_A", dialogue_text="Alpha line.")
            proj_b = _make_renpy_project(root / "Game_B", dialogue_text="Beta line to translate.")
            cfg_path, keys_path, orig_cfg_bytes = _make_global_config(
                root / "cfg",
                global_game_root=proj_a / "work",
            )
            b_tl_path = proj_b / "work" / "game" / "tl" / "schinese" / "script.rpy"
            b_tl_before = b_tl_path.read_bytes()

            run_cfg = prc.resolve_project_run_config(
                project_root=proj_b,
                isolation_root=root / "iso",
                base_config_path=cfg_path,
                api_keys_file=keys_path,
            )
            run_cfg_path = prc.write_project_run_config(run_cfg, root / "b.run_config.json")

            class _FakeBackend:
                def generate(self, request):
                    raw_contents = json.dumps(getattr(request, "contents", []) or [], ensure_ascii=False)
                    import re as _re
                    ids = list(dict.fromkeys(_re.findall(r'\\?"id\\?"\s*:\s*\\?"([^"\\]+)\\?"', raw_contents)))
                    payload = {
                        "translations": [{"id": item_id, "translation": "贝塔译文。"} for item_id in ids]
                    }
                    raw_text = json.dumps(payload, ensure_ascii=False)
                    return SyncGenerationResult(
                        provider="gemini",
                        model="gemini-3.1-flash-lite",
                        execution_mode="sync",
                        response_payload={"candidates": []},
                        response_text=raw_text,
                        parsed=payload,
                        finish_reason="STOP",
                        usage_metadata={"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
                    )

            with (
                mock.patch.object(runtime, "TRANSLATOR_CONFIG", str(cfg_path)),
                mock.patch.object(runtime, "CONFIG_FILE", str(keys_path)),
                mock.patch(
                    "providers.model_profile.build_sync_backend",
                    return_value=_FakeBackend(),
                ),
            ):
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = batch.main(
                        [
                            "sync-start",
                            "--run-config",
                            str(run_cfg_path),
                            "--output",
                            "json",
                            "--strict-exit-codes",
                        ]
                    )
                self.assertEqual(code, 0, stdout.getvalue())
                start_env = cli_contract.parse_result_envelope(stdout.getvalue())
                self.assertEqual(start_env["status"], "completed")
                run_id = start_env["result"]["run_id"]
                run_dir = Path(start_env["artifacts"]["run_dir"]).resolve()
                self.assertTrue(
                    run_dir.is_relative_to(Path(run_cfg.isolation_paths["sync_runs_dir"]).resolve())
                )

                # sync-status resolves the same isolated run
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = batch.main(
                        [
                            "sync-status",
                            "--run-id",
                            run_id,
                            "--run-config",
                            str(run_cfg_path),
                            "--output",
                            "json",
                        ]
                    )
                self.assertEqual(code, 0)
                status_env = cli_contract.parse_result_envelope(stdout.getvalue())
                self.assertEqual(status_env["result"]["run_id"], run_id)

                # check passes without writing back
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = batch.main(
                        [
                            "check",
                            run_id,
                            "--run-config",
                            str(run_cfg_path),
                            "--output",
                            "json",
                        ]
                    )
                self.assertEqual(code, 0)
                check_env = cli_contract.parse_result_envelope(stdout.getvalue())
                self.assertTrue(check_env["ok"])

            # Verify usage ledger landed under B's work_dir, not A's
            self.assertTrue(Path(run_cfg.isolation_paths["usage_ledger_file"]).is_file())
            self.assertFalse((proj_a / "work" / "translation_usage" / "usage_ledger.json").exists())
            # Global config and B's TL script remain untouched (no writeback)
            self.assertEqual(cfg_path.read_bytes(), orig_cfg_bytes)
            self.assertEqual(b_tl_path.read_bytes(), b_tl_before)

    def test_source_index_isolation_and_same_name_projects(self):
        def _fake_adapter(vector):
            return mock.Mock(
                receive=mock.Mock(
                    return_value={
                        "response_payload": {
                            "schema_version": 1,
                            "invalid_usage": False,
                            "rows": [{"index": 0, "vector": list(vector)}],
                        },
                        "usage_metadata": {"input_tokens": 12, "total_tokens": 12, "metadata": {}},
                    }
                )
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj_a = _make_renpy_project(root / "Game_A", dialogue_text="Alpha source line.")
            proj_b = _make_renpy_project(root / "Game_B", dialogue_text="Beta source line.")
            same_1 = _make_renpy_project(root / "group_one" / "SameGame", dialogue_text="Same one unique line.")
            same_2 = _make_renpy_project(root / "group_two" / "SameGame", dialogue_text="Same two unique line.")

            cfg_path, keys_path, orig_cfg_bytes = _make_global_config(
                root / "cfg",
                global_game_root=proj_a / "work",
            )
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_data["batch"]["rag"]["output_dimensionality"] = 3
            cfg_data["batch"]["rag"]["segment_lines"] = 1
            cfg_data["batch"]["source_index"]["enabled"] = True
            orig_cfg_bytes = (json.dumps(cfg_data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            cfg_path.write_bytes(orig_cfg_bytes)

            iso_root = root / "iso"
            rc_b = prc.resolve_project_run_config(
                project_root=proj_b,
                isolation_root=iso_root,
                base_config_path=cfg_path,
                api_keys_file=keys_path,
            )
            rc_1 = prc.resolve_project_run_config(
                project_root=same_1,
                isolation_root=iso_root,
                base_config_path=cfg_path,
                api_keys_file=keys_path,
            )
            rc_2 = prc.resolve_project_run_config(
                project_root=same_2,
                isolation_root=iso_root,
                base_config_path=cfg_path,
                api_keys_file=keys_path,
            )
            self.assertNotEqual(
                rc_1.isolation_paths["source_index_store_dir"],
                rc_2.isolation_paths["source_index_store_dir"],
            )

            cases = [
                (rc_b, [0.1, 0.2, 0.3], "Beta source line."),
                (rc_1, [0.2, 0.3, 0.4], "Same one unique line."),
                (rc_2, [0.5, 0.6, 0.7], "Same two unique line."),
            ]
            for rc, vec, expected_text in cases:
                rc_file = prc.write_project_run_config(rc, root / f"{rc.project['project_key']}.json")
                with (
                    mock.patch.object(runtime, "TRANSLATOR_CONFIG", str(cfg_path)),
                    mock.patch.object(runtime, "CONFIG_FILE", str(keys_path)),
                    mock.patch.object(prc, "_default_isolation_root", return_value=iso_root),
                    mock.patch.object(
                        batch,
                        "build_live_batch_embedding_adapter",
                        return_value=_fake_adapter(vec),
                    ),
                    mock.patch.dict(
                        os.environ,
                        {
                            "GAME_ROOT": str(proj_a / "work"),
                            "SA_GAME_ROOT": str(proj_a / "work"),
                        },
                        clear=False,
                    ),
                ):
                    stdout = io.StringIO()
                    with contextlib.redirect_stdout(stdout):
                        code = batch.main(
                            [
                                "bootstrap-source-index",
                                "--run-config",
                                str(rc_file),
                                "--skip-prepare",
                                "--output",
                                "json",
                            ]
                        )
                self.assertEqual(code, 0, stdout.getvalue())
                env = cli_contract.parse_result_envelope(stdout.getvalue())
                self.assertTrue(env["ok"])
                self.assertEqual(env["status"], "ready")
                store_dir = Path(rc.isolation_paths["source_index_store_dir"])
                self.assertEqual(Path(env["result"]["store_dir"]).resolve(), store_dir.resolve())
                # Verify store contains only this project's text
                store_files = [
                    p
                    for p in store_dir.iterdir()
                    if p.is_file() and p.suffix in {".json", ".jsonl"}
                ]
                self.assertTrue(store_files, f"Expected store files in {store_dir}")
                combined_text = "\n".join(p.read_text(encoding="utf-8") for p in store_files)
                self.assertIn(expected_text, combined_text)
                self.assertNotIn("Alpha source line.", combined_text)

            # Verify same-named projects didn't contaminate each other
            s1_text = "\n".join(
                p.read_text(encoding="utf-8")
                for p in Path(rc_1.isolation_paths["source_index_store_dir"]).iterdir()
                if p.is_file() and p.suffix in {".json", ".jsonl"}
            )
            s2_text = "\n".join(
                p.read_text(encoding="utf-8")
                for p in Path(rc_2.isolation_paths["source_index_store_dir"]).iterdir()
                if p.is_file() and p.suffix in {".json", ".jsonl"}
            )
            self.assertNotIn("Same two unique line.", s1_text)
            self.assertNotIn("Same one unique line.", s2_text)
            # Project A's foreign_idx must not exist, global config byte-unchanged
            self.assertFalse((proj_a / "work" / "foreign_idx").exists())
            self.assertEqual(cfg_path.read_bytes(), orig_cfg_bytes)

    def test_alternating_same_name_projects_in_subprocesses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj_1 = _make_renpy_project(
                root / "group_one" / "SameGame",
                version="1.1",
                dialogue_text="One line.",
                glossary={"non_translatable_exact": ["OneOnly"]},
            )
            proj_2 = _make_renpy_project(
                root / "group_two" / "SameGame",
                version="2.2",
                dialogue_text="TwoOnly",
                glossary={"non_translatable_exact": ["TwoOnly"]},
            )
            cfg_path, keys_path, orig_cfg_bytes = _make_global_config(
                root / "cfg",
                global_game_root=proj_1 / "work",
            )
            rc_1 = prc.resolve_project_run_config(
                project_root=proj_1,
                isolation_root=root / "iso",
                base_config_path=cfg_path,
                api_keys_file=keys_path,
            )
            rc_2 = prc.resolve_project_run_config(
                project_root=proj_2,
                isolation_root=root / "iso",
                base_config_path=cfg_path,
                api_keys_file=keys_path,
            )
            self.assertNotEqual(rc_1.project["project_key"], rc_2.project["project_key"])
            self.assertNotEqual(rc_1.isolation_paths["log_dir"], rc_2.isolation_paths["log_dir"])

            with mock.patch.dict(
                os.environ,
                {"PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"},
                clear=False,
            ):
                res_1 = prc.run_isolated_renpy_command(
                    rc_1,
                    "translate-preflight",
                    ("--strategy", "sync", "--output", "json"),
                    env_overrides={"GAME_ROOT": str(proj_2 / "work"), "SA_GAME_ROOT": str(proj_2 / "work")},
                )
                res_2 = prc.run_isolated_renpy_command(
                    rc_2,
                    "translate-preflight",
                    ("--strategy", "sync", "--output", "json"),
                    env_overrides={"GAME_ROOT": str(proj_1 / "work"), "SA_GAME_ROOT": str(proj_1 / "work")},
                )
            self.assertEqual(res_1.returncode, 0, res_1.stderr)
            self.assertEqual(res_2.returncode, 0, res_2.stderr)
            self.assertIsNotNone(res_1.envelope)
            self.assertIsNotNone(res_2.envelope)
            self.assertEqual(
                Path(res_1.envelope["result"]["project"]["root"]).resolve(),
                (proj_1 / "work").resolve(),
            )
            self.assertEqual(res_1.envelope["result"]["counts"]["pending_items"], 1)
            self.assertEqual(
                Path(res_2.envelope["result"]["project"]["root"]).resolve(),
                (proj_2 / "work").resolve(),
            )
            self.assertEqual(res_2.envelope["result"]["counts"]["pending_items"], 0)
            self.assertEqual(cfg_path.read_bytes(), orig_cfg_bytes)

    def test_blocking_invalid_target_engine_mismatch_and_drift_never_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj_a = _make_renpy_project(root / "Game_A", dialogue_text="Valid A.")
            cfg_path, keys_path, orig_cfg_bytes = _make_global_config(
                root / "cfg",
                global_game_root=proj_a / "work",
            )

            # Missing path
            with self.assertRaises(prc.ProjectRunConfigError) as ctx:
                prc.resolve_project_run_config(
                    project_root=root / "does_not_exist",
                    base_config_path=cfg_path,
                    api_keys_file=keys_path,
                )
            self.assertEqual(ctx.exception.code, prc.ERROR_TARGET_INVALID)

            # Invalid tl_subdir traversal
            with self.assertRaises(prc.ProjectRunConfigError) as ctx:
                prc.resolve_project_run_config(
                    project_root=proj_a,
                    tl_subdir="../escape",
                    base_config_path=cfg_path,
                    api_keys_file=keys_path,
                )
            self.assertEqual(ctx.exception.code, prc.ERROR_TARGET_INVALID)

            # Engine mismatches: MV, MZ, Tyrano, SugarCube HTML, empty dir
            mv_dir = root / "mv_game"
            (mv_dir / "data").mkdir(parents=True)
            (mv_dir / "js").mkdir(parents=True)
            (mv_dir / "js" / "rpg_core.js").write_text("// mv", encoding="utf-8")

            mz_dir = root / "mz_game"
            (mz_dir / "data").mkdir(parents=True)
            (mz_dir / "js").mkdir(parents=True)
            (mz_dir / "js" / "rmmz_core.js").write_text("// mz", encoding="utf-8")

            tyrano_dir = root / "tyrano_game"
            (tyrano_dir / "work" / "tl").mkdir(parents=True)

            sc_dir = root / "sc_game"
            sc_dir.mkdir(parents=True)
            (sc_dir / "index.html").write_text("<html></html>", encoding="utf-8")

            empty_dir = root / "empty_game"
            empty_dir.mkdir(parents=True)

            for bad_dir in (mv_dir, mz_dir, tyrano_dir, sc_dir, empty_dir):
                with self.subTest(bad_dir=bad_dir.name):
                    with self.assertRaises(prc.ProjectRunConfigError) as ctx:
                        prc.resolve_project_run_config(
                            project_root=bad_dir,
                            base_config_path=cfg_path,
                            api_keys_file=keys_path,
                        )
                    self.assertEqual(ctx.exception.code, prc.ERROR_ENGINE_MISMATCH)

            # Snapshot drift
            proj_b = _make_renpy_project(root / "Game_B", version="1.0", dialogue_text="Original B.")
            b_cfg = prc.resolve_project_run_config(
                project_root=proj_b,
                isolation_root=root / "iso",
                base_config_path=cfg_path,
                api_keys_file=keys_path,
            )
            (proj_b / "work" / "game" / "tl" / "schinese" / "script.rpy").write_text(
                'translate schinese start_0001:\n    # "Changed B."\n    ""\n',
                encoding="utf-8",
            )
            with self.assertRaises(prc.ProjectRunConfigError) as ctx:
                prc.verify_project_run_config(b_cfg)
            self.assertEqual(ctx.exception.code, prc.ERROR_SNAPSHOT_CHANGED)
            self.assertIn("tl_files_digest", ctx.exception.details["changed_fields"])

            # Tampered fingerprint
            saved = prc.write_project_run_config(b_cfg, root / "tampered.json")
            data = json.loads(saved.read_text(encoding="utf-8"))
            data["project"]["name"] = "Tampered Name"
            saved.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(prc.ProjectRunConfigError) as ctx:
                prc.load_project_run_config(saved)
            self.assertEqual(ctx.exception.code, prc.ERROR_RUN_CONFIG_INVALID)

            # Forbidden writeback commands
            for forbidden in ("apply", "work-apply", "apply-revisions"):
                with self.subTest(forbidden=forbidden):
                    with self.assertRaises(prc.ProjectRunConfigError) as ctx:
                        prc.validate_isolated_command(forbidden)
                    self.assertEqual(ctx.exception.code, prc.ERROR_WRITEBACK_FORBIDDEN)

            self.assertEqual(cfg_path.read_bytes(), orig_cfg_bytes)


if __name__ == "__main__":
    unittest.main()
