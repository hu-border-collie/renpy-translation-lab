"""Tests for #719 batch preprocessing, template protection, and readiness checks (P3)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest import mock
import zlib

from execution import project_run_config as prc
from execution.queue_contracts import ItemStatus, JobStatus, QueueMode, StageStatus
from execution.queue_prepare import (
    PREPARE_SDK_MISSING,
    PREPARE_TEMPLATE_OVERWRITE_RISK,
    PREPARE_UNTRUSTED_CUSTOM_COMMAND,
    PREPARE_WORK_MISSING_NO_ORIGINAL,
    PrepareOptions,
    ReadinessStatus,
    hash_directory_files,
    run_project_prepare,
)
from execution.queue_store import QueueStore
from execution.queue_worker import QueueWorker, StageExecutionResult
from execution.queue_contracts import AttemptStatus


def _write_fake_renpy_sdk(sdk_dir: Path, *, tl_script_body: str, marker_file: Path | None = None) -> Path:
    """Create a minimal synthetic Ren'Py SDK directory that generates TL files deterministically."""
    sdk_dir.mkdir(parents=True, exist_ok=True)
    # Satisfy is_renpy_sdk_dir() which checks renpy.py + renpy/__init__.py
    (sdk_dir / "renpy").mkdir(exist_ok=True)
    (sdk_dir / "renpy" / "__init__.py").write_text("# synthetic sdk\n", encoding="utf-8")
    marker_stmt = (
        f"pathlib.Path({str(marker_file)!r}).write_text('called', encoding='utf-8')\n"
        if marker_file is not None
        else ""
    )
    launcher_code = (
        "import pathlib, sys\n"
        f"{marker_stmt}"
        "args = sys.argv[1:]\n"
        "target = pathlib.Path(args[0])\n"
        "lang = args[2] if len(args) > 2 else 'schinese'\n"
        "tl_dir = target / 'game' / 'tl' / lang\n"
        "tl_dir.mkdir(parents=True, exist_ok=True)\n"
        f"(tl_dir / 'script.rpy').write_text({tl_script_body!r}, encoding='utf-8')\n"
    )
    (sdk_dir / "renpy.py").write_text(launcher_code, encoding="utf-8")
    return sdk_dir


def _build_synthetic_rpa3(archive_path: Path, files: dict[str, bytes]) -> Path:
    """Write a minimal valid RPA-3.0 archive containing *files*."""
    key = 0x12345678
    body = bytearray()
    header_placeholder = b"RPA-3.0 " + b"0" * 16 + b" " + f"{key:08x}".encode("ascii") + b"\n"
    body.extend(header_placeholder)
    index: dict[str, list[tuple[int, int, bytes]]] = {}
    for name, content in files.items():
        offset = len(body)
        body.extend(content)
        index[name] = [(offset ^ key, len(content) ^ key, b"")]
    index_offset = len(body)
    body.extend(zlib.compress(pickle.dumps(index)))
    header = f"RPA-3.0 {index_offset:016x} {key:08x}\n".encode("ascii")
    body[: len(header)] = header
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path.write_bytes(bytes(body))
    return archive_path


def _seed_original_only(project_root: Path, *, text: str = "Hello world.") -> Path:
    orig_game = project_root / "original" / "game"
    orig_game.mkdir(parents=True, exist_ok=True)
    (orig_game / "options.rpy").write_text('define config.version = "1.0.0"\n', encoding="utf-8")
    (orig_game / "script.rpy").write_text(f'label start:\n    "{text}"\n', encoding="utf-8")
    return project_root


def _seed_work_with_tl(
    project_root: Path,
    *,
    tl_content: str,
    include_original: bool = True,
) -> Path:
    if include_original:
        _seed_original_only(project_root)
    work_game = project_root / "work" / "game"
    work_game.mkdir(parents=True, exist_ok=True)
    (work_game / "options.rpy").write_text('define config.version = "1.0.0"\n', encoding="utf-8")
    (work_game / "script.rpy").write_text('label start:\n    "Hello world."\n', encoding="utf-8")
    tl_dir = work_game / "tl" / "schinese"
    tl_dir.mkdir(parents=True, exist_ok=True)
    (tl_dir / "script.rpy").write_text(tl_content, encoding="utf-8")
    return project_root


def _write_cfg(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _write_keys(path: Path, keys: list[str] | None = None) -> Path:
    path.write_text(json.dumps({"api_keys": list(keys or [])}), encoding="utf-8")
    return path


class QueuePrepareTests(unittest.TestCase):
    def _resolve_rc(
        self,
        root: Path,
        proj: Path,
        cfg_path: Path,
        *,
        keys: list[str] | None = None,
    ) -> prc.ProjectRunConfig:
        keys_name = "api_keys_with_key.json" if keys else "api_keys.json"
        keys_path = _write_keys(root / keys_name, keys)
        return prc.resolve_project_run_config(
            project_root=proj,
            isolation_root=root / "iso",
            base_config_path=cfg_path,
            api_keys_file=keys_path,
        )

    def _make_base_cfg(self, root: Path, *, sdk_dir: Path | None = None, extra_prepare: dict | None = None, extra: dict | None = None) -> Path:
        prepare = {
            "enabled": True,
            "unpack_rpa": True,
            "generate_template": True,
            "refresh_existing_template": True,
            "language": "schinese",
            "renpy_sdk_dir": str(sdk_dir) if sdk_dir else "",
            **(extra_prepare or {}),
        }
        payload = {
            "engine": "renpy",
            "game_root": str(root / "unrelated_global_project"),
            "tl_subdir": "game/tl/schinese",
            "prepare": prepare,
            **(extra or {}),
        }
        return _write_cfg(root / "translator_config.json", payload)

    def test_missing_work_bootstraps_and_generates_tl_without_touching_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = _seed_original_only(root / "Game_NoWork", text="Welcome!")
            sdk = _write_fake_renpy_sdk(
                root / "fake_sdk",
                tl_script_body='translate schinese start_0001:\n    # "Welcome!"\n    ""\n',
            )
            cfg_path = self._make_base_cfg(root, sdk_dir=sdk)
            orig_cfg_bytes = cfg_path.read_bytes()
            orig_hashes = hash_directory_files(proj / "original" / "game")

            rc = self._resolve_rc(root, proj, cfg_path, keys=[])
            res = run_project_prepare(rc, options=PrepareOptions(local_only=True))

            self.assertEqual(res["readiness"], ReadinessStatus.READY.value, res)
            self.assertTrue((proj / "work" / "game" / "tl" / "schinese" / "script.rpy").is_file())
            self.assertTrue(Path(res["prepare_receipt_path"]).is_file())
            self.assertTrue(res["updated_run_config_path"])
            self.assertEqual(hash_directory_files(proj / "original" / "game"), orig_hashes)
            self.assertEqual(cfg_path.read_bytes(), orig_cfg_bytes)
            self.assertTrue(res["billing_summary"]["zero_billable_calls"])

    def test_missing_work_without_original_is_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Only create work/game/tl empty? Construct run_config pointing to missing original & work.
            proj = _seed_original_only(root / "Game_Ghost")
            cfg_path = self._make_base_cfg(root)
            rc = self._resolve_rc(root, proj, cfg_path, keys=[])
            # Remove original after resolving to simulate missing original/work during prepare.
            import shutil

            shutil.rmtree(proj / "original")
            res = run_project_prepare(rc, options=PrepareOptions(local_only=True))
            self.assertEqual(res["readiness"], ReadinessStatus.BLOCKED.value)
            self.assertEqual(res["error_code"], PREPARE_WORK_MISSING_NO_ORIGINAL)

    def test_prepare_prices_selected_sync_profile_and_reads_cli_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = _seed_work_with_tl(root / "Game_Profile", tl_content='translate schinese strings:\n    old "Yes"\n    new ""\n')
            rc = self._resolve_rc(root, proj, self._make_base_cfg(root, sdk_dir=None), keys=[])
            cost = {"status": "known", "estimated_cost_max": 0.3}
            fake_result = mock.Mock()
            fake_result.to_payload.return_value = {"counts": {"pending_items": 1}, "cost": cost}
            with (
                mock.patch.dict(os.environ, {"REN_QUEUE_PROFILE": "selected"}),
                mock.patch("execution.preflight_service.run_translate_preflight", return_value=fake_result) as preflight,
            ):
                result = run_project_prepare(rc, options=PrepareOptions(local_only=True))
            self.assertEqual(preflight.call_args.args[0].profile, "selected")
            self.assertEqual(result["billing_summary"]["translation_estimate"], cost)

    def test_existing_tl_reused_when_sdk_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = _seed_work_with_tl(
                root / "Game_ExistingTL",
                tl_content='translate schinese start_0001:\n    # "Hello world."\n    ""\n',
            )
            cfg_path = self._make_base_cfg(root, sdk_dir=None)
            rc = self._resolve_rc(root, proj, cfg_path, keys=[])
            res = run_project_prepare(rc, options=PrepareOptions(local_only=True))
            self.assertEqual(res["readiness"], ReadinessStatus.READY.value, res)
            tpl_step = next(s for s in res["steps"] if s["name"] == "generate_template")
            self.assertTrue(tpl_step["reused"])

    def test_missing_tl_and_missing_sdk_is_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = _seed_original_only(root / "Game_NoSDK")
            cfg_path = self._make_base_cfg(root, sdk_dir=None)
            rc = self._resolve_rc(root, proj, cfg_path, keys=[])
            res = run_project_prepare(rc, options=PrepareOptions(local_only=True))
            self.assertEqual(res["readiness"], ReadinessStatus.BLOCKED.value)
            self.assertEqual(res["error_code"], PREPARE_SDK_MISSING)

    def test_partial_manual_translations_template_protection_isolate_and_block(self):
        manual_tl = (
            'translate schinese start_0001:\n'
            '    # "Hello world."\n'
            '    "你好，世界。"\n\n'
            'translate schinese start_0002:\n'
            '    # "Second line."\n'
            '    ""\n'
        )
        sdk_overwrite_tl = (
            'translate schinese start_0001:\n'
            '    # "Hello world."\n'
            '    ""\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj_iso = _seed_work_with_tl(root / "Game_ManualIso", tl_content=manual_tl)
            sdk_iso = _write_fake_renpy_sdk(root / "sdk_iso", tl_script_body=sdk_overwrite_tl)
            cfg_iso = self._make_base_cfg(root, sdk_dir=sdk_iso)
            rc_iso = self._resolve_rc(root, proj_iso, cfg_iso, keys=[])
            tl_file = proj_iso / "work" / "game" / "tl" / "schinese" / "script.rpy"
            before_bytes = tl_file.read_bytes()

            res_iso = run_project_prepare(
                rc_iso,
                options=PrepareOptions(local_only=True, template_protection="isolate"),
            )
            self.assertEqual(res_iso["readiness"], ReadinessStatus.READY.value, res_iso)
            self.assertEqual(tl_file.read_bytes(), before_bytes)
            self.assertEqual(res_iso["manual_translations"]["protection_action"], "isolated_generation")
            self.assertTrue(Path(res_iso["isolated_template_dir"]).is_dir())

            # Now verify template_protection="block" refuses refresh without invoking SDK.
            proj_blk = _seed_work_with_tl(root / "Game_ManualBlock", tl_content=manual_tl)
            marker = root / "sdk_should_not_run.marker"
            sdk_blk = _write_fake_renpy_sdk(root / "sdk_blk", tl_script_body=sdk_overwrite_tl, marker_file=marker)
            cfg_blk = self._make_base_cfg(root, sdk_dir=sdk_blk)
            rc_blk = self._resolve_rc(root, proj_blk, cfg_blk, keys=[])
            tl_blk_file = proj_blk / "work" / "game" / "tl" / "schinese" / "script.rpy"
            before_blk = tl_blk_file.read_bytes()

            res_blk = run_project_prepare(
                rc_blk,
                options=PrepareOptions(local_only=True, template_protection="block"),
            )
            self.assertEqual(res_blk["readiness"], ReadinessStatus.BLOCKED.value)
            self.assertEqual(res_blk["error_code"], PREPARE_TEMPLATE_OVERWRITE_RISK)
            self.assertFalse(marker.exists())
            self.assertEqual(tl_blk_file.read_bytes(), before_blk)

    def test_fully_translated_project_reports_no_translation_needed_and_skips_downstream(self):
        done_tl = (
            'translate schinese start_0001:\n'
            '    # "Hello world."\n'
            '    "你好，世界。"\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = _seed_work_with_tl(root / "Game_Done", tl_content=done_tl)
            cfg_path = self._make_base_cfg(
                root,
                sdk_dir=None,
                extra_prepare={"refresh_existing_template": False},
            )
            rc = self._resolve_rc(root, proj, cfg_path, keys=[])
            rc_path = prc.write_project_run_config(rc, root / "rc_done.json")

            res = run_project_prepare(rc, options=PrepareOptions(local_only=True))
            self.assertEqual(res["readiness"], ReadinessStatus.NO_TRANSLATION_NEEDED.value, res)

            # Verify QueueStore auto-skips translate & check when prepare reports no_translation_needed.
            db_path = root / "queue.sqlite3"
            store = QueueStore(db_path)
            job = store.create_job(
                QueueMode.PREPARE_AND_TRANSLATE,
                [
                    {
                        "project_id": "done",
                        "project_key": rc.project["project_key"],
                        "project_root": rc.project["project_root"],
                        "run_config_path": str(rc_path),
                    }
                ],
            )
            called_stages: list[str] = []

            class _FakeRunner:
                def run(self, claim, *, on_spawn, on_heartbeat):
                    called_stages.append(claim["stage_name"])
                    on_spawn(123, 1.0, ["fake"], "")
                    return StageExecutionResult(
                        status=AttemptStatus.SUCCEEDED,
                        exit_code=0,
                        result=res,
                    )

            final = QueueWorker(store, stage_runner=_FakeRunner()).run_job(job["job_id"])
            self.assertEqual(called_stages, ["prepare"])
            self.assertEqual(final["status"], JobStatus.COMPLETED.value)
            item = final["items"][0]
            self.assertEqual(item["status"], ItemStatus.SUCCEEDED.value)
            self.assertEqual(item["readiness"], ReadinessStatus.NO_TRANSLATION_NEEDED.value)
            stage_map = {s["stage_name"]: s["status"] for s in item["stages"]}
            self.assertEqual(stage_map["prepare"], StageStatus.SUCCEEDED.value)
            self.assertEqual(stage_map["translate"], StageStatus.SKIPPED.value)
            self.assertEqual(stage_map["check"], StageStatus.SKIPPED.value)

    def test_untrusted_custom_commands_are_refused_without_subprocess(self):
        cases = (
            {"unpack_command": ["cmd", "/c", "echo hi"]},
            {"template_command": ["python", "-c", "print(1)"]},
            {"allow_shell_commands": True},
        )
        for idx, extra_prep in enumerate(cases):
            with self.subTest(extra_prep=extra_prep), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                proj = _seed_work_with_tl(
                    root / f"Game_BadCmd{idx}",
                    tl_content='translate schinese start_0001:\n    # "Hello."\n    ""\n',
                )
                cfg_path = self._make_base_cfg(root, extra_prepare=extra_prep)
                rc = self._resolve_rc(root, proj, cfg_path, keys=[])
                with mock.patch("subprocess.run") as mock_run:
                    res = run_project_prepare(rc, options=PrepareOptions(local_only=True))
                mock_run.assert_not_called()
                self.assertEqual(res["readiness"], ReadinessStatus.BLOCKED.value)
                self.assertEqual(res["error_code"], PREPARE_UNTRUSTED_CUSTOM_COMMAND)

    def test_builtin_rpa_unpack_extracts_scripts_without_custom_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "Game_RPA"
            orig_game = proj / "original" / "game"
            _build_synthetic_rpa3(
                orig_game / "archive.rpa",
                {"script.rpy": b'label start:\n    "From archive."\n'},
            )
            sdk = _write_fake_renpy_sdk(
                root / "sdk_rpa",
                tl_script_body='translate schinese start_0001:\n    # "From archive."\n    ""\n',
            )
            cfg_path = self._make_base_cfg(root, sdk_dir=sdk)
            rc = self._resolve_rc(root, proj, cfg_path, keys=[])
            res = run_project_prepare(rc, options=PrepareOptions(local_only=True))
            self.assertEqual(res["readiness"], ReadinessStatus.READY.value, res)
            self.assertTrue((proj / "work" / "game" / "script.rpy").is_file())
            script_step = next(s for s in res["steps"] if s["name"] == "script_prepare")
            self.assertEqual(script_step["details"].get("extracted_rpa_scripts"), 1)

    def test_local_only_skips_all_billable_steps_and_repeat_run_reuses_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = _seed_work_with_tl(
                root / "Game_Ctx",
                tl_content='translate schinese start_0001:\n    # "Hello world."\n    ""\n',
            )
            cfg_path = self._make_base_cfg(
                root,
                extra={
                    "sync": {
                        "rag": {"enabled": True},
                        "source_index": {"enabled": True},
                        "project_analysis": {"inject_published_brief": True},
                    },
                    "batch": {
                        "project_analysis": {"enabled": True},
                    },
                    "prepare": {
                        "enabled": True,
                        "generate_template": True,
                        "refresh_existing_template": False,
                        "sync_keywords": True,
                    },
                },
            )
            rc = self._resolve_rc(root, proj, cfg_path, keys=["synthetic-test-key"])
            calls: list[str] = []

            def _make_runner(name: str, artifact_dir: str):
                def _run(_cfg):
                    calls.append(name)
                    Path(artifact_dir).mkdir(parents=True, exist_ok=True)
                    return {"artifact_path": artifact_dir}
                return _run

            runners = {
                "project_analysis_structure": _make_runner("project_analysis_structure", rc.isolation_paths["project_analysis_store_dir"]),
                "glossary_keywords": _make_runner("glossary_keywords", str(Path(rc.assets["glossary_file"]).parent)),
                "project_analysis_generate": _make_runner("project_analysis_generate", rc.isolation_paths["project_analysis_store_dir"]),
                "source_index": _make_runner("source_index", rc.isolation_paths["source_index_store_dir"]),
                "rag": _make_runner("rag", rc.isolation_paths["rag_store_dir"]),
            }

            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k not in {"GEMINI_API_KEY", "GOOGLE_API_KEY", "SA_GEMINI_API_KEY"}
            }
            with mock.patch.dict(os.environ, clean_env, clear=True):
                # Run 1: local_only=True -> ONLY offline structure runs; ZERO billable calls.
                res_local = run_project_prepare(rc, options=PrepareOptions(local_only=True), context_runners=runners)
                self.assertEqual(res_local["readiness"], ReadinessStatus.READY.value, res_local)
                self.assertEqual(calls, ["project_analysis_structure"])
                self.assertTrue(res_local["billing_summary"]["zero_billable_calls"])
                for step_name in ("glossary_keywords", "project_analysis_generate", "source_index", "rag"):
                    step = next(s for s in res_local["steps"] if s["name"] == step_name)
                    self.assertEqual(step["status"], "skipped_local_only")

                # Run 2: allow billable context -> executes 4 billable steps once; structure reused!
                calls.clear()
                res_bill = run_project_prepare(rc, options=PrepareOptions(local_only=False), context_runners=runners)
                self.assertEqual(res_bill["readiness"], ReadinessStatus.READY.value, res_bill)
                self.assertEqual(
                    set(calls),
                    {"glossary_keywords", "project_analysis_generate", "source_index", "rag"},
                )

                # Run 3: repeat run -> matching receipt reuses ALL steps with ZERO billable calls!
                calls.clear()
                res_repeat = run_project_prepare(rc, options=PrepareOptions(local_only=False), context_runners=runners)
                self.assertEqual(res_repeat["readiness"], ReadinessStatus.READY.value, res_repeat)
                self.assertTrue(res_repeat["artifact_reuse"]["receipt_matched"])
                self.assertEqual(calls, [])
                self.assertTrue(res_repeat["billing_summary"]["zero_billable_calls"])

                # Verify local_only=False with empty api_keys.json and no Gemini env vars blocks readiness.
                rc_nokey = self._resolve_rc(root, proj, cfg_path, keys=[])
                res_nokey = run_project_prepare(rc_nokey, options=PrepareOptions(local_only=False), context_runners=runners)
                self.assertEqual(res_nokey["readiness"], ReadinessStatus.BLOCKED.value)
                self.assertEqual(res_nokey["error_code"], "CREDENTIAL_UNAVAILABLE")

    def test_mixed_multi_project_queue_continues_past_blocked_item(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_ready = _seed_work_with_tl(
                root / "Game_Ready",
                tl_content='translate schinese start_0001:\n    # "Hello world."\n    ""\n',
            )
            p_done = _seed_work_with_tl(
                root / "Game_AlreadyDone",
                tl_content='translate schinese start_0001:\n    # "Hello world."\n    "你好。"\n',
            )
            p_blocked = _seed_original_only(root / "Game_BlockedNoSDK")
            cfg_path = self._make_base_cfg(root, sdk_dir=None, extra_prepare={"refresh_existing_template": False})

            db_path = root / "queue.sqlite3"
            store = QueueStore(db_path)
            items = []
            for pid, proj in (("ready", p_ready), ("done", p_done), ("blocked", p_blocked)):
                rc = self._resolve_rc(root, proj, cfg_path, keys=[])
                rc_path = prc.write_project_run_config(rc, root / f"rc_{pid}.json")
                items.append(
                    {
                        "project_id": pid,
                        "project_key": rc.project["project_key"],
                        "project_root": rc.project["project_root"],
                        "run_config_path": str(rc_path),
                    }
                )

            job = store.create_job(QueueMode.PREPARE_ONLY, items, options={"prepare": {"local_only": True}})
            final = QueueWorker(store).run_job(job["job_id"])

            self.assertEqual(final["status"], JobStatus.COMPLETED_WITH_ERRORS.value, final)
            by_id = {it["project_id"]: it for it in final["items"]}
            self.assertEqual(by_id["ready"]["status"], ItemStatus.SUCCEEDED.value)
            self.assertEqual(by_id["ready"]["readiness"], ReadinessStatus.READY.value)
            self.assertEqual(by_id["done"]["status"], ItemStatus.SUCCEEDED.value)
            self.assertEqual(by_id["done"]["readiness"], ReadinessStatus.NO_TRANSLATION_NEEDED.value)
            self.assertEqual(by_id["blocked"]["status"], ItemStatus.BLOCKED.value)
            self.assertEqual(by_id["blocked"]["error_code"], PREPARE_SDK_MISSING)


if __name__ == "__main__":
    unittest.main()
