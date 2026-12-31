"""Tests for Issue #761 tranche 1: shared preflight application service."""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from execution import preflight_service
from execution import project_run_config as prc
from execution import queue_execution
from execution import queue_policy
from execution import queue_prepare
from foundation import cli_contract
from providers import model_profiles_editor as editor
from providers import model_routing_reader as reader


REPO_ROOT = Path(__file__).resolve().parents[2]


def _routing_section(*, strategy: str = "sync", model: str = "gemini-3.5-flash") -> dict:
    section = editor.add_provider(
        editor.empty_section(),
        label="Gemini",
        adapter="gemini",
        provider="gemini",
        credential_kind="api_keys_json",
        credential_name="api_keys",
        credential_env_name="GEMINI_API_KEY",
    )
    section = editor.add_profile(
        section,
        label="Gemini Main",
        provider_id="gemini",
        model=model,
    )
    return editor.set_defaults(
        section,
        primary_profile_id="gemini-main",
        execution_strategy=strategy,
    )


def _coverage_report(*, status: str = "ready", counts: dict | None = None):
    return SimpleNamespace(
        coverage_status=status,
        classification_counts=dict(counts or {}),
        invariant_errors=(),
        source_changed_during_scan=False,
        coverage_digest="cov-digest-1",
    )


def _fake_context(
    section: dict,
    *,
    pending_count: int = 2,
    request_count: int = 1,
    coverage_status: str = "ready",
    coverage_counts: dict | None = None,
    plan_fingerprint: str = "plan-fp-761",
):
    routing_plan = reader.read_routing_plan({"model_routing": section})
    requests = []
    chunks = []
    if pending_count > 0:
        for idx in range(request_count):
            ids = [f"item-{idx}-{j}" for j in range(pending_count)] if idx == 0 else [f"item-{idx}"]
            requests.append(
                SimpleNamespace(
                    expected_ids=ids,
                    system_instruction="Translate accurately.",
                    user_prompt="Hello world.",
                    generation_config={"max_output_tokens": 1024},
                )
            )
            chunks.append(SimpleNamespace(chunk_id=f"chunk-{idx}"))
    identity = SimpleNamespace(
        to_dict=lambda: {
            "engine": "renpy",
            "adapter_version": "1",
            "project_identity_digest": "proj-digest",
            "source_snapshot_fingerprint": "src-fp",
            "file_digests": {"script.rpy": "sha"},
        }
    )
    documents = [SimpleNamespace(file_rel_path="script.rpy")]
    pending_jobs = (
        [{"file_rel_path": "script.rpy", "tasks": [{"id": "item-0-0", "text": "Hello world.", "line": 1}]}]
        if requests
        else []
    )
    return SimpleNamespace(
        plan_build=SimpleNamespace(
            plan=SimpleNamespace(
                chunks=chunks,
                source_identity=identity,
                plan_fingerprint=plan_fingerprint,
            ),
            requests=requests,
        ),
        routing_plan=routing_plan,
        adapter_snapshot=SimpleNamespace(
            project=SimpleNamespace(source_documents=documents),
            report=_coverage_report(
                status=coverage_status,
                counts=coverage_counts if coverage_counts is not None else {"translatable": pending_count},
            ),
            inventory=None,
        ),
        pending_jobs=pending_jobs,
        captures=(),
        config_snapshot={},
        retrieval_dependencies={},
    )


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


def _make_cfg_and_keys(root: Path, *, extra_config: dict | None = None, keys: list[str] | None = None) -> tuple[Path, Path]:
    cfg_payload = {
        "engine": "renpy",
        "game_root": str(root / "unrelated_global"),
        "tl_subdir": "game/tl/schinese",
        "prepare": {"enabled": False},
        **(extra_config or {}),
    }
    cfg_path = root / "translator_config.json"
    cfg_path.write_text(json.dumps(cfg_payload), encoding="utf-8")
    keys_path = root / "api_keys.json"
    keys_path.write_text(json.dumps({"api_keys": list(keys if keys is not None else [])}), encoding="utf-8")
    return cfg_path, keys_path


def _clean_env() -> dict[str, str]:
    return {
        k: v
        for k, v in os.environ.items()
        if k not in {"GEMINI_API_KEY", "GOOGLE_API_KEY", "SA_GEMINI_API_KEY"}
    }


class PreflightServiceIsolationTests(unittest.TestCase):
    def test_service_and_queue_policy_run_without_cli_or_runtime_imports(self) -> None:
        code = r"""
import importlib.abc
import sys
from types import SimpleNamespace

BLOCKED = {"gemini_translate_batch", "gemini_translate", "translator_runtime", "extract_relations"}

class BlockEntrypoints(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.partition(".")[0]
        if root in BLOCKED:
            raise AssertionError(f"Forbidden import from preflight service: {fullname}")

sys.meta_path.insert(0, BlockEntrypoints())

from execution import preflight_service, queue_policy
from providers import model_profiles_editor as editor, model_routing_reader as reader

section = editor.set_defaults(
    editor.add_profile(
        editor.add_provider(
            editor.empty_section(),
            label="Gemini",
            adapter="gemini",
            provider="gemini",
            credential_kind="api_keys_json",
            credential_name="api_keys",
            credential_env_name="GEMINI_API_KEY",
        ),
        label="Gemini Main",
        provider_id="gemini",
        model="gemini-3.5-flash",
    ),
    primary_profile_id="gemini-main",
    execution_strategy="sync",
)
routing_plan = reader.read_routing_plan({"model_routing": section})
ctx = SimpleNamespace(
    plan_build=SimpleNamespace(
        plan=SimpleNamespace(
            chunks=[SimpleNamespace(chunk_id="c1")],
            source_identity=SimpleNamespace(to_dict=lambda: {"engine": "renpy", "adapter_version": "1", "project_identity_digest": "d", "source_snapshot_fingerprint": "f", "file_digests": {"a.rpy": "s"}}),
            plan_fingerprint="fp-iso",
        ),
        requests=[SimpleNamespace(expected_ids=["u1"], system_instruction="sys", user_prompt="usr", generation_config={"max_output_tokens": 512})],
    ),
    routing_plan=routing_plan,
    adapter_snapshot=SimpleNamespace(
        project=SimpleNamespace(source_documents=[SimpleNamespace(file_rel_path="a.rpy")]),
        report=SimpleNamespace(coverage_status="ready", classification_counts={"translatable": 1}, invariant_errors=(), source_changed_during_scan=False, coverage_digest="cov"),
        inventory=None,
    ),
    pending_jobs=[{"file_rel_path": "a.rpy", "tasks": [{"id": "u1", "text": "hi", "line": 1}]}],
)
req = preflight_service.PreflightRequest(strategy="sync", queue_run=True)
snap = preflight_service.build_sync_context_snapshot(
    ctx,
    engine="renpy",
    strategy="sync",
    config={},
    model_routing_section=section,
    base_dir="C:/proj/work",
    tl_dir="C:/proj/work/game/tl/schinese",
    target_language="schinese",
    chunk_max_items=60,
    chunk_max_chars=18000,
    max_output_tokens=1024,
)
res = preflight_service.run_translate_preflight(
    req,
    context_loader=lambda _r: snap,
    credential_loader=lambda _p: "synthetic-key",
)
assert res.status == "ready", res
assert res.is_ready is True
assert res.pending_items == 1
assert res.cost["status"] == "known"
assert res.quality_summary["status"] == "not_available"
assert preflight_service.summarize_preflight_coverage(ctx.adapter_snapshot)["completion"] == "confirmed"
assert preflight_service.summarize_preflight_quality(plan_fingerprint="fp-iso", base_dir="C:/proj/work", tl_dir="C:/proj/work/game/tl/schinese", strategy="sync")["status"] == "not_available"
budget = preflight_service.evaluate_durable_sync_budget(config={}, engine="renpy", requests=ctx.plan_build.requests, queue_run=True)
assert budget.blocked is False
prep_dec = queue_policy.evaluate_queue_prepare_preflight(res, local_only=True, require_credentials=False)
assert prep_dec.status == "ready"
tx_dec = queue_policy.evaluate_queue_translate_preflight(res, has_scoped_templates=True)
assert tx_dec.allow_dispatch is True
for forbidden in BLOCKED:
    assert forbidden not in sys.modules, f"{forbidden} was imported"
"""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


class PreflightServiceContractTests(unittest.TestCase):
    def test_request_validation_and_structured_errors(self) -> None:
        with self.assertRaises(preflight_service.PreflightError) as ctx_strat:
            preflight_service.PreflightRequest(strategy="invalid_mode")
        self.assertEqual(
            ctx_strat.exception.code, preflight_service.PreflightErrorCode.INVALID_STRATEGY
        )
        machine_err = ctx_strat.exception.to_machine_error()
        self.assertEqual(machine_err.code_name, "PREFLIGHT_INVALID_STRATEGY")
        self.assertEqual(machine_err.semantic_exit_code, cli_contract.EXIT_USAGE)

        for field_name in ("max_total_attempts", "max_elapsed_seconds", "max_in_flight"):
            with self.subTest(field=field_name):
                with self.assertRaises(preflight_service.PreflightError) as ctx_num:
                    preflight_service.PreflightRequest(**{field_name: -1})
                self.assertEqual(
                    ctx_num.exception.code,
                    preflight_service.PreflightErrorCode.INVALID_ARGUMENT,
                )
                self.assertEqual(
                    ctx_num.exception.semantic_exit_code, cli_contract.EXIT_USAGE
                )

    def test_result_to_payload_round_trip_and_immutability(self) -> None:
        section = _routing_section()
        ctx = _fake_context(section, pending_count=2)
        snap = preflight_service.build_sync_context_snapshot(
            ctx,
            engine="renpy",
            strategy="sync",
            config={},
            model_routing_section=section,
            base_dir="C:/proj/work",
            tl_dir="C:/proj/work/game/tl/schinese",
            target_language="schinese",
            chunk_max_items=60,
            chunk_max_chars=18000,
            max_output_tokens=1024,
        )
        result = preflight_service.evaluate_translate_preflight(
            preflight_service.PreflightRequest(strategy="sync"),
            snap,
            credential_loader=lambda _p: "key",
        )
        self.assertIsInstance(result, preflight_service.PreflightResult)
        self.assertIsInstance(result.risks, tuple)
        payload = result.to_payload()
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["status"], "ready")
        self.assertEqual(payload["plan_contract"], "shared_translation_plan")
        self.assertEqual(payload["counts"]["pending_items"], 2)
        self.assertEqual(payload["cost"]["status"], "known")
        self.assertEqual(payload["coverage"]["completion"], "confirmed")
        self.assertEqual(payload["quality_summary"]["status"], "not_available")

    def test_sugarcube_offline_batch_preserves_null_run_budget_and_suppresses_sync_budget_risk(self) -> None:
        from types import SimpleNamespace as NS

        section = _routing_section(strategy="gemini_batch")
        ctx = _fake_context(section, pending_count=2)
        sc_settings = NS(
            source_html=Path("C:/sc/source.html"),
            output_html=Path("C:/sc/nonexistent_zh.html"),
            glossary_input_budget=512,
            macro_setting_input_budget=512,
        )
        sc_snapshot = NS(
            project=ctx.adapter_snapshot.project,
            report=ctx.adapter_snapshot.report,
            inventory=None,
            settings=sc_settings,
            relocation_error="",
            review_error="",
        )
        ctx.adapter_snapshot = sc_snapshot
        ctx.plan_build.plan.glossary_preflight = {}
        ctx.plan_build.plan.macro_setting_preflight = {}
        ctx.plan_build.requests[0].metadata = {}
        ctx.run_budget = {"initial_requests": 1, "blocked": True}
        ctx.budget_risk = {
            "code": "SUGARCUBE_RUN_ATTEMPT_LIMIT",
            "severity": "error",
            "message": "should not leak into offline batch",
        }
        ctx.macro_file_status = "unconfigured"
        ctx.macro_warning = ""
        ctx.offline_batch = NS(
            parts=(),
            summary=lambda: {
                "request_count": 1,
                "part_count": 1,
                "jsonl_bytes": 128,
                "parts": [
                    {
                        "file": "part-0001.jsonl",
                        "request_count": 1,
                        "jsonl_bytes": 128,
                        "estimated_enqueued_tokens": 64,
                    }
                ],
            },
        )
        snap = preflight_service.build_sync_context_snapshot(
            ctx,
            engine="sugarcube",
            strategy="gemini_batch",
            config={},
            model_routing_section=section,
            base_dir="C:/sc",
            tl_dir="C:/sc",
            target_language="schinese",
            chunk_max_items=1,
            chunk_max_chars=18000,
            max_output_tokens=1024,
        )
        with (
            mock.patch(
                "execution.sugarcube_batch_offline.estimate_batch_cost",
                return_value={"status": "unknown", "reason": "test"},
            ),
            mock.patch(
                "execution.sugarcube_sync.glossary_preflight",
                return_value={
                    "matched": 0,
                    "included": 0,
                    "estimated_units": 0,
                    "budget_per_request": 512,
                    "truncated_by_budget": 0,
                    "truncated_by_input": 0,
                    "cross_passage_rows_evicted": 0,
                    "same_passage_rows_evicted": 0,
                    "omitted_terms": [],
                },
            ),
            mock.patch(
                "execution.sugarcube_sync.macro_setting_preflight",
                return_value={
                    "status": "unconfigured",
                    "included_requests": 0,
                    "required_units_per_request": 0,
                    "budget_per_request": 512,
                    "over_budget_units": 0,
                    "estimated_units": 0,
                    "over_budget_requests": 0,
                    "over_input_requests": 0,
                    "cross_passage_rows_evicted": 0,
                    "same_passage_rows_evicted": 0,
                },
            ),
        ):
            sc_result = preflight_service.evaluate_translate_preflight(
                preflight_service.PreflightRequest(strategy="gemini_batch", sugarcube_batch=True),
                snap,
            )
        self.assertIsNone(sc_result.run_budget)
        sc_payload = sc_result.to_payload()
        self.assertIn("run_budget", sc_payload)
        self.assertIsNone(sc_payload["run_budget"])
        self.assertNotIn(
            "SUGARCUBE_RUN_ATTEMPT_LIMIT",
            [r["code"] for r in sc_payload["risks"]],
        )

        # Non-SugarCube gemini_batch continues to omit run_budget
        rp_ctx = _fake_context(section, pending_count=2)
        rp_snap = preflight_service.build_sync_context_snapshot(
            rp_ctx,
            engine="renpy",
            strategy="gemini_batch",
            config={},
            model_routing_section=section,
            base_dir="C:/proj/work",
            tl_dir="C:/proj/work/game/tl/schinese",
            target_language="schinese",
            chunk_max_items=60,
            chunk_max_chars=18000,
            max_output_tokens=1024,
        )
        rp_result = preflight_service.evaluate_translate_preflight(
            preflight_service.PreflightRequest(strategy="gemini_batch"),
            rp_snap,
            credential_loader=lambda _p: "key",
        )
        self.assertNotIn("run_budget", rp_result.to_payload())

    def test_invalid_strategy_exit_code_consistent_and_blank_normalizes_to_sync(self) -> None:
        with self.assertRaises(preflight_service.PreflightError) as req_exc:
            preflight_service.PreflightRequest(strategy="invalid_mode")
        self.assertEqual(req_exc.exception.code, preflight_service.PreflightErrorCode.INVALID_STRATEGY)
        self.assertEqual(req_exc.exception.semantic_exit_code, cli_contract.EXIT_USAGE)

        with self.assertRaises(preflight_service.PreflightError) as res_exc:
            preflight_service.resolve_preflight_strategy(requested_strategy="invalid_mode")
        self.assertEqual(res_exc.exception.code, preflight_service.PreflightErrorCode.INVALID_STRATEGY)
        self.assertEqual(res_exc.exception.semantic_exit_code, cli_contract.EXIT_USAGE)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = _seed_renpy_project(
                root / "Game_Strat",
                tl_content='translate schinese s1:\n    # "Hello world."\n    ""\n',
            )
            cfg_path, keys_path = _make_cfg_and_keys(root, keys=["synthetic-key"])
            rc = prc.resolve_project_run_config(
                project_root=proj,
                isolation_root=root / "iso",
                base_config_path=cfg_path,
                api_keys_file=keys_path,
            )
            with self.assertRaises(preflight_service.PreflightError) as qp_exc:
                queue_prepare.run_isolated_renpy_preflight(
                    rc,
                    runtime_module=SimpleNamespace(),
                    strategy="gemini_batch",
                )
            self.assertEqual(qp_exc.exception.code, preflight_service.PreflightErrorCode.INVALID_STRATEGY)
            self.assertEqual(qp_exc.exception.semantic_exit_code, cli_contract.EXIT_USAGE)

            ctx = _fake_context(_routing_section(), pending_count=1)
            fake_rt = SimpleNamespace(
                TRANSLATOR_CONFIG=str(cfg_path),
                MODEL_ROUTING_CONFIG=_routing_section(),
                BASE_DIR=str(proj / "work"),
                TL_DIR=str(proj / "work" / "game" / "tl" / "schinese"),
                GENERATION_TARGET_LANGUAGE="schinese",
                MAX_ITEMS=60,
                MAX_CHARS=18000,
                SYNC_RAG_ENABLED=False,
                SYNC_SOURCE_INDEX_ENABLED=False,
                SYNC_STORY_MEMORY_ENABLED=False,
                SYNC_PROJECT_ANALYSIS_INJECT_PUBLISHED_BRIEF=False,
                SYNC_CONTEXT_BEFORE=0,
                SYNC_CONTEXT_AFTER=0,
                SYNC_MACRO_SETTING_FILE="",
                PREP_ENABLED=False,
                prepare_sync_translation_execution_context=lambda **_kw: ctx,
                sync_plan_retrieval_enabled=lambda: False,
                current_sync_analysis_text=lambda *_a, **_kw: "",
            )
            with mock.patch("providers.model_capability_probe.default_credential_loader", return_value="key"):
                blank_res = queue_prepare.run_isolated_renpy_preflight(
                    rc,
                    runtime_module=fake_rt,
                    strategy="",
                )
            self.assertEqual(blank_res.strategy, "sync")

    def test_isolated_renpy_preflight_derives_timeout_after_reload_across_projects(self) -> None:
        import translator_runtime as runtime

        saved_runtime = runtime.snapshot_runtime_config()
        with ExitStack() as stack:
            stack.callback(runtime.apply_runtime_config, saved_runtime)
            stack.enter_context(mock.patch.object(runtime, "TRANSLATOR_CONFIG", runtime.TRANSLATOR_CONFIG))
            stack.enter_context(mock.patch.object(runtime, "CONFIG_FILE", runtime.CONFIG_FILE))
            stack.enter_context(mock.patch.object(runtime, "SYNC_TIMEOUT_SECONDS", 120))
            stack.enter_context(mock.patch("providers.model_capability_probe.default_credential_loader", return_value="synthetic-key"))

            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                specs = (
                    ("ProjA", {"sync": {"timeout_seconds": 300}}, 300, "config:sync.timeout_seconds"),
                    ("ProjB", {}, 120, "default"),
                    ("ProjC", {"sync": {"timeout_seconds": 45}}, 45, "config:sync.timeout_seconds"),
                )
                last_rc = None
                for name, extra_cfg, expected_timeout, expected_source in specs:
                    proj = _seed_renpy_project(
                        root / name,
                        tl_content='translate schinese s1:\n    # "Hello world."\n    ""\n',
                    )
                    cfg_dir = root / f"{name}_cfg"
                    cfg_dir.mkdir(parents=True, exist_ok=True)
                    cfg_path, keys_path = _make_cfg_and_keys(
                        cfg_dir,
                        extra_config=extra_cfg,
                        keys=["synthetic-key"],
                    )
                    rc = prc.resolve_project_run_config(
                        project_root=proj,
                        isolation_root=root / f"{name}_iso",
                        base_config_path=cfg_path,
                        api_keys_file=keys_path,
                    )
                    iso_cfg_path = root / f"{name}_iso_cfg.json"
                    iso_cfg_path.write_text(
                        json.dumps(prc.materialize_isolated_translator_config(rc)),
                        encoding="utf-8",
                    )
                    runtime.TRANSLATOR_CONFIG = str(iso_cfg_path)
                    runtime.CONFIG_FILE = str(keys_path)
                    res = queue_prepare.run_isolated_renpy_preflight(
                        rc,
                        runtime_module=runtime,
                        strategy="sync",
                    )
                    self.assertEqual(runtime.SYNC_TIMEOUT_SECONDS, expected_timeout, name)
                    self.assertEqual(
                        res.run_budget["attempt_timeout_seconds"],
                        expected_timeout,
                        name,
                    )
                    self.assertEqual(
                        res.run_budget["override_sources"]["attempt_timeout_seconds"],
                        expected_source,
                        name,
                    )
                    last_rc = rc

                # Explicit attempt_timeout_seconds override is preserved.
                override_res = queue_prepare.run_isolated_renpy_preflight(
                    last_rc,
                    runtime_module=runtime,
                    strategy="sync",
                    attempt_timeout_seconds=180,
                )
                self.assertEqual(override_res.run_budget["attempt_timeout_seconds"], 180)


class PreflightServiceParityAndQueueTests(unittest.TestCase):
    def test_service_cli_and_queue_produce_same_policy_decisions(self) -> None:
        import gemini_translate_batch as batch
        import translator_runtime as runtime

        cases = (
            ("ready", {}, "key", 2, "ready", {}),
            ("missing_credential", {}, "", 2, "ready", {}),
            ("missing_embedding_profile", {"rag": True}, "key", 2, "ready", {}),
            ("unconfirmed_zero_pending", {}, "key", 0, "attention", {"unknown": 1}),
            ("budget_blocked", {}, "key", 2, "ready", {"translatable": 2}),
        )
        for name, extra_sources, cred_val, pending, cov_status, cov_counts in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                section = _routing_section()
                proj = _seed_renpy_project(
                    root / "Game",
                    tl_content='translate schinese s1:\n    # "Hello world."\n    ""\n',
                )
                extra_cfg = {"sync": {"max_total_attempts_per_run": 1}} if name == "budget_blocked" else {}
                cfg_path, keys_path = _make_cfg_and_keys(root, extra_config=extra_cfg)
                rc = prc.resolve_project_run_config(
                    project_root=proj,
                    isolation_root=root / "iso",
                    base_config_path=cfg_path,
                    api_keys_file=keys_path,
                )
                ctx = _fake_context(
                    section,
                    pending_count=pending,
                    request_count=(2 if name == "budget_blocked" else 1),
                    coverage_status=cov_status,
                    coverage_counts=cov_counts or None,
                )
                sources = {
                    "rag": bool(extra_sources.get("rag")),
                    "source_index": False,
                    "story_memory": False,
                    "project_analysis_brief": False,
                    "local_context": {"before": 0, "after": 0},
                    "macro_setting_file": "",
                }
                sync_runs_dir = str(rc.isolation_paths["sync_runs_dir"])
                cfg_obj = {"sync": {"max_total_attempts_per_run": 1}} if name == "budget_blocked" else {}

                # (a) Direct shared service
                snap = preflight_service.build_sync_context_snapshot(
                    ctx,
                    engine="renpy",
                    strategy="sync",
                    config=cfg_obj,
                    model_routing_section=section,
                    base_dir=str(proj / "work"),
                    tl_dir=str(proj / "work" / "game" / "tl" / "schinese"),
                    target_language="schinese",
                    chunk_max_items=60,
                    chunk_max_chars=18000,
                    max_output_tokens=0,
                    context_sources=sources,
                    sync_runs_dir=sync_runs_dir,
                )
                svc_payload = preflight_service.evaluate_translate_preflight(
                    preflight_service.PreflightRequest(strategy="sync"),
                    snap,
                    credential_loader=lambda _p, v=cred_val: v,
                ).to_payload()

                # (b) CLI adapter
                parser = batch.build_arg_parser()
                args = parser.parse_args(["translate-preflight", "--strategy", "sync", "--output", "json"])
                patches = (
                    mock.patch.object(runtime, "MODEL_ROUTING_CONFIG", section),
                    mock.patch.object(runtime, "BASE_DIR", str(proj / "work")),
                    mock.patch.object(runtime, "TL_DIR", str(proj / "work" / "game" / "tl" / "schinese")),
                    mock.patch.object(runtime, "GENERATION_TARGET_LANGUAGE", "schinese"),
                    mock.patch.object(runtime, "LOG_DIR", str(Path(sync_runs_dir).parent)),
                    mock.patch.object(runtime, "MAX_ITEMS", 60),
                    mock.patch.object(runtime, "MAX_CHARS", 18000),
                    mock.patch.object(runtime, "SYNC_RAG_ENABLED", bool(extra_sources.get("rag"))),
                    mock.patch.object(runtime, "SYNC_SOURCE_INDEX_ENABLED", False),
                    mock.patch.object(runtime, "SYNC_STORY_MEMORY_ENABLED", False),
                    mock.patch.object(runtime, "SYNC_PROJECT_ANALYSIS_INJECT_PUBLISHED_BRIEF", False),
                    mock.patch.object(runtime, "SYNC_CONTEXT_BEFORE", 0),
                    mock.patch.object(runtime, "SYNC_CONTEXT_AFTER", 0),
                    mock.patch.object(runtime, "SYNC_MACRO_SETTING_FILE", ""),
                    mock.patch.object(runtime, "PREP_ENABLED", False),
                    mock.patch.object(runtime, "prepare_sync_translation_execution_context", return_value=ctx),
                    mock.patch.object(batch, "_read_translator_config_object", return_value=cfg_obj),
                    mock.patch.object(batch, "_durable_sync_root_dir", return_value=sync_runs_dir),
                    mock.patch("providers.model_capability_probe.default_credential_loader", return_value=cred_val),
                )
                with ExitStack() as stack:
                    for patcher in patches:
                        stack.enter_context(patcher)
                    cli_payload = batch.run_translate_preflight(args)

                # (c) Queue isolated helper
                fake_rt = SimpleNamespace(
                    TRANSLATOR_CONFIG=str(cfg_path),
                    MODEL_ROUTING_CONFIG=section,
                    BASE_DIR=str(proj / "work"),
                    TL_DIR=str(proj / "work" / "game" / "tl" / "schinese"),
                    GENERATION_TARGET_LANGUAGE="schinese",
                    MAX_ITEMS=60,
                    MAX_CHARS=18000,
                    SYNC_TIMEOUT_SECONDS=120,
                    SYNC_RAG_ENABLED=bool(extra_sources.get("rag")),
                    SYNC_SOURCE_INDEX_ENABLED=False,
                    SYNC_STORY_MEMORY_ENABLED=False,
                    SYNC_PROJECT_ANALYSIS_INJECT_PUBLISHED_BRIEF=False,
                    SYNC_CONTEXT_BEFORE=0,
                    SYNC_CONTEXT_AFTER=0,
                    SYNC_MACRO_SETTING_FILE="",
                    PREP_ENABLED=False,
                    prepare_sync_translation_execution_context=lambda **_kw: ctx,
                    sync_plan_retrieval_enabled=lambda: bool(extra_sources.get("rag")),
                    current_sync_analysis_text=lambda *_a, **_kw: "",
                )
                with mock.patch("providers.model_capability_probe.default_credential_loader", return_value=cred_val):
                    queue_payload = queue_prepare.run_isolated_renpy_preflight(
                        rc,
                        runtime_module=fake_rt,
                        strategy="sync",
                        profile="",
                        queue_run=False,
                    ).to_payload()

                for key in ("status", "counts", "cost", "coverage", "risks", "run_budget"):
                    self.assertEqual(cli_payload[key], svc_payload[key], f"{name}: cli vs svc {key}")
                    self.assertEqual(queue_payload[key], svc_payload[key], f"{name}: queue vs svc {key}")

    def test_rejected_preflight_causes_zero_dispatch_in_queue_translate(self) -> None:
        scenarios = (
            ("missing_credential", [{"code": "CREDENTIAL_UNAVAILABLE", "severity": "error", "message": "no key"}], 2, "confirmed"),
            ("missing_embedding_profile", [{"code": "EMBEDDING_PROFILE_UNAVAILABLE", "severity": "error", "message": "no emb"}], 2, "confirmed"),
            ("unconfirmed_coverage", [], 0, "unconfirmed"),
            ("preflight_error_raised", None, 2, "confirmed"),
        )
        for name, risks, pending, completion in scenarios:
            with self.subTest(scenario=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                proj = _seed_renpy_project(
                    root / "Game",
                    tl_content='translate schinese s1:\n    # "Hello world."\n    ""\n',
                )
                cfg_path, keys_path = _make_cfg_and_keys(root)
                rc = prc.resolve_project_run_config(
                    project_root=proj,
                    isolation_root=root / "iso",
                    base_config_path=cfg_path,
                    api_keys_file=keys_path,
                )
                start_calls: list[str] = []

                def _preflight():
                    if risks is None:
                        raise preflight_service.PreflightError(
                            preflight_service.PreflightErrorCode.CONTEXT_LOAD_FAILED,
                            "Synthetic context failure",
                        )
                    return {
                        "status": "blocked",
                        "counts": {"files_with_pending": 1 if pending else 0, "pending_items": pending, "chunks": 1 if pending else 0},
                        "coverage": {"completion": completion},
                        "risks": risks,
                    }

                with mock.patch.dict(os.environ, _clean_env(), clear=True):
                    result = queue_execution.run_project_translate(
                        rc,
                        client_token=f"queue:j:{name}",
                        preflight_fn=_preflight,
                        start_fn=lambda tok, _f: start_calls.append(tok) or {},
                    )
                self.assertEqual(result["status"], "blocked", result)
                self.assertFalse(result["model_calls_dispatched"])
                self.assertEqual(len(start_calls), 0)

    def test_queue_specific_permissions_and_budget_gate(self) -> None:
        cred_only = {
            "status": "blocked",
            "counts": {"pending_items": 3},
            "coverage": {"completion": "confirmed"},
            "cost": {"status": "known", "estimated_cost_min": 0.2, "estimated_cost_max": 0.5, "currency": "USD"},
            "risks": [{"code": "CREDENTIAL_UNAVAILABLE", "severity": "error", "message": "missing key"}],
        }
        # local_only without require_credentials defers credential check as warning
        dec_local = queue_policy.evaluate_queue_prepare_preflight(
            cred_only, local_only=True, require_credentials=False
        )
        self.assertEqual(dec_local.status, "ready")
        self.assertEqual(len(dec_local.warnings), 1)
        self.assertIn("CREDENTIAL_UNAVAILABLE".lower()[:4], dec_local.warnings[0].lower())

        # local_only=False or require_credentials=True blocks
        self.assertEqual(
            queue_policy.evaluate_queue_prepare_preflight(
                cred_only, local_only=False, require_credentials=False
            ).status,
            "blocked",
        )
        self.assertEqual(
            queue_policy.evaluate_queue_prepare_preflight(
                cred_only, local_only=True, require_credentials=True
            ).status,
            "blocked",
        )

        # EMBEDDING_PROFILE_UNAVAILABLE always blocks even in local_only mode
        emb_blocked = {
            "status": "blocked",
            "counts": {"pending_items": 3},
            "coverage": {"completion": "confirmed"},
            "risks": [{"code": "EMBEDDING_PROFILE_UNAVAILABLE", "severity": "error", "message": "no embedding profile"}],
        }
        dec_emb = queue_policy.evaluate_queue_prepare_preflight(
            emb_blocked, local_only=True, require_credentials=False
        )
        self.assertEqual(dec_emb.status, "blocked")
        self.assertEqual(dec_emb.error_code, "EMBEDDING_PROFILE_UNAVAILABLE")

        # Missing scoped TL templates blocks queue translate with QUEUE_TEMPLATE_MISSING
        dec_tpl = queue_policy.evaluate_queue_translate_preflight(
            {"counts": {"pending_items": 0}, "coverage": {"completion": "confirmed"}, "risks": []},
            has_scoped_templates=False,
        )
        self.assertFalse(dec_tpl.allow_dispatch)
        self.assertEqual(dec_tpl.error_code, "QUEUE_TEMPLATE_MISSING")

        # Queue auto-sizing vs direct CLI run budget
        requests = [SimpleNamespace(expected_ids=[f"id-{i}"]) for i in range(120)]
        direct_eval = preflight_service.evaluate_durable_sync_budget(
            config={}, engine="renpy", requests=requests, queue_run=False
        )
        queue_eval = preflight_service.evaluate_durable_sync_budget(
            config={}, engine="renpy", requests=requests, queue_run=True
        )
        self.assertTrue(direct_eval.blocked)
        self.assertFalse(queue_eval.blocked)

        # queue_policy dispatch budget consumes preflight cost and blocks over budget / unknown pricing
        over_est = queue_policy.estimate_stage_dispatch(
            {"stage_name": "translate"},
            {"stages": [{"stage_name": "prepare", "result": {"preflight": cred_only}}]},
        )
        budget_over = queue_policy.evaluate_dispatch_budget(
            budget_usd=0.25,
            ledger_summary={"actual_spent_usd": 0.0, "reserved_usd": 0.0, "unknown_cost_count": 0},
            stage_estimate=over_est,
        )
        self.assertFalse(budget_over.allow)
        self.assertEqual(budget_over.pause_code, queue_policy.QueuePauseCode.BUDGET_EXCEEDED.value)

        unknown_est = queue_policy.estimate_stage_dispatch(
            {"stage_name": "translate"},
            {"stages": [{"stage_name": "prepare", "result": {"preflight": {"cost": {"status": "unknown", "reason": "pricing_unavailable"}}}}]},
        )
        budget_unk = queue_policy.evaluate_dispatch_budget(
            budget_usd=5.0,
            ledger_summary={"actual_spent_usd": 0.0, "reserved_usd": 0.0, "unknown_cost_count": 0},
            stage_estimate=unknown_est,
        )
        self.assertFalse(budget_unk.allow)
        self.assertEqual(budget_unk.pause_code, queue_policy.QueuePauseCode.PRICING_UNKNOWN.value)


class PreflightCliEntrypointTests(unittest.TestCase):
    def test_cli_translate_preflight_json_and_text_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = _seed_renpy_project(
                root / "Game_CLI",
                tl_content='translate schinese start_0001:\n    # "Hello world."\n    ""\n',
            )
            cfg_path, keys_path = _make_cfg_and_keys(root, keys=["synthetic-cli-key"])
            rc = prc.resolve_project_run_config(
                project_root=proj,
                isolation_root=root / "iso",
                base_config_path=cfg_path,
                api_keys_file=keys_path,
            )
            rc_path = prc.write_project_run_config(rc, root / "run_config.json")
            env = {
                **_clean_env(),
                "PYTHONIOENCODING": "utf-8",
                "PYTHONUTF8": "1",
            }
            json_proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "gemini_translate_batch.py"),
                    "translate-preflight",
                    "--strategy",
                    "sync",
                    "--run-config",
                    str(rc_path),
                    "--output",
                    "json",
                    "--non-interactive",
                ],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=60,
                check=False,
            )
            self.assertEqual(json_proc.returncode, 0, json_proc.stdout + json_proc.stderr)
            envelope = cli_contract.parse_result_envelope(json_proc.stdout)
            self.assertTrue(envelope["ok"])
            self.assertEqual(envelope["command"], "translate-preflight")
            self.assertEqual(envelope["status"], "ready")
            result = envelope["result"]
            self.assertEqual(result["schema_version"], 1)
            self.assertEqual(result["strategy"], "sync")
            self.assertEqual(result["counts"]["pending_items"], 1)
            self.assertIn("cost", result)
            self.assertIn("coverage", result)
            self.assertIn("quality_summary", result)

            text_proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "gemini_translate_batch.py"),
                    "translate-preflight",
                    "--strategy",
                    "sync",
                    "--run-config",
                    str(rc_path),
                    "--non-interactive",
                ],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=60,
                check=False,
            )
            self.assertEqual(text_proc.returncode, 0, text_proc.stdout + text_proc.stderr)
            self.assertIn("Preflight ready: strategy=sync", text_proc.stdout)
            self.assertIn("pending_items=1", text_proc.stdout)
            self.assertIn("成本：", text_proc.stdout)
            self.assertIn("文本覆盖：", text_proc.stdout)
            self.assertIn("质量摘要：", text_proc.stdout)


if __name__ == "__main__":
    unittest.main()
