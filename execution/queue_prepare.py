"""Batch preprocessing, template protection, and translation readiness (#719).

Implements P3 of Epic #716 for isolated Ren'Py projects without ever writing
model translations back to game scripts. Reuses P1 (``ProjectRunConfig``),
``bootstrap-work``, built-in trusted RPA unpacking, ``generate-template``
(with isolated staging when manual translations exist), optional context
preparation (distinguishing offline vs billable steps), and
``translate-preflight``.

Key invariants:
- ``original/game`` is strictly read-only and verified unchanged by SHA-256.
- Existing manual translations are protected: ``template_protection="isolate"``
  runs template generation inside an isolated staging copy and copies only
  brand-new ``.rpy`` files into ``tl_dir``; ``template_protection="block"``
  refuses template refresh immediately without invoking the SDK.
- Untrusted custom prepare commands (``prepare.unpack_command``,
  ``prepare.template_command``, or ``prepare.allow_shell_commands=True``) are
  always refused with zero subprocesses spawned.
- ``local_only=True`` (the default) guarantees zero model or embedding calls.
- Repeat runs reuse matching artifacts recorded in ``prepare_receipt.json``.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Callable, Mapping, Sequence

from engine_adapters.contracts import ProjectDiscoveryRequest
from engine_adapters.coverage import evaluate_coverage_completion
from engine_adapters.renpy import RenPyAdapter, build_translation_snapshot
from execution import preflight_service
from execution import project_run_config as prc
from execution import queue_policy
from foundation import atomic_io, cli_contract, config_store
from foundation.runtime_config_values import (
    coerce_normalized_rel_path_set,
    normalize_rel_path,
)

PREPARE_RECEIPT_SCHEMA_VERSION = 1
PREPARE_RECEIPT_FILENAME = "prepare_receipt.json"

# Stable error / block codes for P3 prepare outcomes.
PREPARE_UNTRUSTED_CUSTOM_COMMAND = "PREPARE_UNTRUSTED_CUSTOM_COMMAND"
PREPARE_WORK_MISSING_NO_ORIGINAL = "PREPARE_WORK_MISSING_NO_ORIGINAL"
PREPARE_SDK_MISSING = "PREPARE_SDK_MISSING"
PREPARE_TEMPLATE_DISABLED = "PREPARE_TEMPLATE_DISABLED"
PREPARE_TEMPLATE_OVERWRITE_RISK = "PREPARE_TEMPLATE_OVERWRITE_RISK"
PREPARE_TEMPLATE_GENERATION_FAILED = "PREPARE_TEMPLATE_GENERATION_FAILED"
PREPARE_ORIGINAL_MUTATED = "PREPARE_ORIGINAL_MUTATED"
PREPARE_MANUAL_TL_MUTATED = "PREPARE_MANUAL_TL_MUTATED"
PREPARE_BILLABLE_STEP_FAILED = "PREPARE_BILLABLE_STEP_FAILED"
PREPARE_PREFLIGHT_FAILED = "PREPARE_PREFLIGHT_FAILED"

_BILLABLE_STEP_NAMES = (
    "glossary_keywords",
    "project_analysis_generate",
    "source_index",
    "rag",
)
_SCRIPT_SUFFIXES_NO_TL = frozenset({".rpy", ".rpyc", ".rpym", ".rpymc"})


class ReadinessStatus(str, Enum):
    """Per-project readiness judgment produced by P3 prepare."""

    READY = "ready"
    NO_TRANSLATION_NEEDED = "no_translation_needed"
    BLOCKED = "blocked"


class TemplateProtectionMode(str, Enum):
    """Policy when refreshing templates on a project with manual translations."""

    ISOLATE = "isolate"
    BLOCK = "block"


class BillingClass(str, Enum):
    """Explicit classification of whether a prepare step may incur charges."""

    OFFLINE = "offline"
    BILLABLE = "billable"


@dataclass(frozen=True)
class PrepareOptions:
    """User/queue options controlling P3 prepare execution."""

    local_only: bool = True
    template_protection: str = TemplateProtectionMode.ISOLATE.value
    enable_keywords: bool | None = None
    enable_project_analysis: bool | None = None
    enable_source_index: bool | None = None
    enable_rag: bool | None = None
    require_credentials: bool = False
    strategy: str = "sync"

    def __post_init__(self) -> None:
        if self.template_protection not in {m.value for m in TemplateProtectionMode}:
            raise ValueError(
                f"Unsupported template_protection {self.template_protection!r}; "
                "expected 'isolate' or 'block'."
            )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "PrepareOptions":
        raw = dict(data or {})
        raw_tp = str(raw.get("template_protection") or TemplateProtectionMode.ISOLATE.value).strip().lower()
        return cls(
            local_only=bool(raw.get("local_only", True)),
            template_protection=raw_tp,
            enable_keywords=raw.get("enable_keywords") if raw.get("enable_keywords") is not None else None,
            enable_project_analysis=(
                raw.get("enable_project_analysis") if raw.get("enable_project_analysis") is not None else None
            ),
            enable_source_index=(
                raw.get("enable_source_index") if raw.get("enable_source_index") is not None else None
            ),
            enable_rag=raw.get("enable_rag") if raw.get("enable_rag") is not None else None,
            require_credentials=bool(raw.get("require_credentials", False)),
            strategy=str(raw.get("strategy") or "sync").strip() or "sync",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "local_only": self.local_only,
            "template_protection": self.template_protection,
            "enable_keywords": self.enable_keywords,
            "enable_project_analysis": self.enable_project_analysis,
            "enable_source_index": self.enable_source_index,
            "enable_rag": self.enable_rag,
            "require_credentials": self.require_credentials,
            "strategy": self.strategy,
        }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _stamp_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _is_non_empty_command(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple)):
        return any(str(tok).strip() for tok in value)
    return bool(value)


def detect_untrusted_prepare_commands(
    effective_settings: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Return violations for any custom or shell prepare command settings."""
    prepare = effective_settings.get("prepare") if isinstance(effective_settings, Mapping) else None
    if not isinstance(prepare, Mapping):
        return []
    violations: list[dict[str, Any]] = []
    if bool(prepare.get("allow_shell_commands")):
        violations.append(
            {
                "field": "prepare.allow_shell_commands",
                "reason": "Shell prepare commands are forbidden in batch queue execution.",
            }
        )
    for field_name in ("unpack_command", "template_command"):
        if _is_non_empty_command(prepare.get(field_name)):
            violations.append(
                {
                    "field": f"prepare.{field_name}",
                    "reason": f"Custom command '{field_name}' is not trusted in batch queue execution.",
                }
            )
    return violations


def hash_directory_files(root: Path | str) -> dict[str, str]:
    """Return deterministic ``{rel_posix: sha256}`` map for every file under *root*."""
    base = Path(root)
    if not base.is_dir():
        return {}
    digests: dict[str, str] = {}
    for path in sorted(
        (p for p in base.rglob("*") if p.is_file()),
        key=lambda item: item.relative_to(base).as_posix().lower(),
    ):
        rel = path.relative_to(base).as_posix()
        digests[rel] = atomic_io.file_sha256(path)
    return digests


def _matches_filters(
    rel_posix: str,
    include_files: frozenset[str],
    include_prefixes: frozenset[str],
) -> bool:
    if not include_files and not include_prefixes:
        return True
    normalized = normalize_rel_path(rel_posix)
    if normalized in include_files:
        return True
    return any(
        normalized == prefix or normalized.startswith(prefix.rstrip("/") + "/")
        for prefix in include_prefixes
    )


def list_tl_rpy_files(
    tl_dir: Path,
    *,
    include_files: Sequence[str] = (),
    include_prefixes: Sequence[str] = (),
) -> list[Path]:
    """List existing template scripts in the same scope for prepare and translate."""
    if not tl_dir.is_dir():
        return []
    inc_files = frozenset(coerce_normalized_rel_path_set(list(include_files)))
    inc_prefixes = frozenset(coerce_normalized_rel_path_set(list(include_prefixes)))
    result: list[Path] = []
    for path in sorted(
        (p for p in tl_dir.rglob("*.rpy") if p.is_file()),
        key=lambda item: item.relative_to(tl_dir).as_posix().lower(),
    ):
        rel = path.relative_to(tl_dir).as_posix()
        if _matches_filters(rel, inc_files, inc_prefixes):
            result.append(path)
    return result


def inspect_tl_state(
    work_dir: Path | str,
    tl_dir: Path | str,
    *,
    tl_subdir: str = prc.DEFAULT_TL_SUBDIR,
    target_language: str = "",
    include_files: Sequence[str] = (),
    include_prefixes: Sequence[str] = (),
) -> dict[str, Any]:
    """Inspect ``tl_dir`` authoritatively using :class:`RenPyAdapter`."""
    tl_path = Path(tl_dir)
    work_path = Path(work_dir)
    rpy_files = list_tl_rpy_files(
        tl_path,
        include_files=include_files,
        include_prefixes=include_prefixes,
    )
    file_digests = {
        path.relative_to(tl_path).as_posix(): atomic_io.file_sha256(path)
        for path in rpy_files
    }
    if not rpy_files:
        return {
            "tl_subdir": str(tl_subdir),
            "tl_dir": str(tl_path),
            "tl_rpy_count": 0,
            "has_existing_tl": False,
            "translated_count": 0,
            "pending_count": 0,
            "has_manual_translations": False,
            "translated_files": [],
            "coverage_completion": "unknown",
            "coverage_reasons": ["tl_missing"],
            "file_digests": file_digests,
        }

    adapter = RenPyAdapter()
    snapshot = build_translation_snapshot(
        adapter,
        ProjectDiscoveryRequest(
            project_root=str(work_path),
            localization_root=str(tl_path),
            target_language=str(target_language or ""),
            include_files=tuple(include_files),
            include_prefixes=tuple(include_prefixes),
        ),
        include_occurrences=False,
        include_task_payloads=False,
    )
    counts = dict(snapshot.report.classification_counts or {})
    translated_count = int(counts.get("already_translated") or 0)
    pending_count = int(counts.get("translatable") or 0)
    translated_files = sorted(
        rel
        for rel, entry in (snapshot.progress_by_file or {}).items()
        if int((entry or {}).get("translated_count") or 0) > 0
    )
    assessment = evaluate_coverage_completion(snapshot.report)
    return {
        "tl_subdir": str(tl_subdir),
        "tl_dir": str(tl_path),
        "tl_rpy_count": len(rpy_files),
        "has_existing_tl": True,
        "translated_count": translated_count,
        "pending_count": pending_count,
        "has_manual_translations": translated_count > 0,
        "translated_files": translated_files,
        "coverage_completion": str(assessment.completion),
        "coverage_reasons": list(assessment.reasons),
        "file_digests": file_digests,
    }


def _has_non_tl_scripts(game_dir: Path) -> bool:
    if not game_dir.is_dir():
        return False
    for path in game_dir.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(game_dir).as_posix()
        if rel.lower().startswith("tl/"):
            continue
        if path.suffix.lower() in _SCRIPT_SUFFIXES_NO_TL:
            return True
    return False


def _work_dir_has_game_content(work_dir: Path, tl_dir: Path) -> bool:
    work_game_dir = work_dir / "game"
    if work_game_dir.is_dir():
        try:
            if any(work_game_dir.iterdir()):
                return True
        except OSError:
            pass
    return bool(list_tl_rpy_files(tl_dir))


def _rewrite_command_for_stage(
    command: Sequence[Any],
    *,
    source_root: str,
    stage_root: str,
) -> list[str]:
    norm_src = os.path.normcase(os.path.normpath(source_root))
    rewritten: list[str] = []
    for raw in command:
        token = str(raw)
        if os.path.normcase(os.path.normpath(token)) == norm_src:
            rewritten.append(stage_root)
        elif source_root in token:
            rewritten.append(token.replace(source_root, stage_root))
        else:
            rewritten.append(token)
    return rewritten


def _run_isolated_template_generation(
    work_dir: Path,
    tl_dir: Path,
    tl_subdir: str,
    *,
    staging_root: Path,
    template_info: Mapping[str, Any],
    language: str,
) -> dict[str, Any]:
    """Run template generation against a staged copy without touching existing TL files."""
    work_stage = staging_root / "work_stage"
    isolated_tl_out = staging_root / "isolated_tl"
    if staging_root.exists():
        shutil.rmtree(staging_root, ignore_errors=True)
    stage_game = work_stage / "game"
    stage_game.mkdir(parents=True, exist_ok=True)
    isolated_tl_out.mkdir(parents=True, exist_ok=True)

    # Copy work/game excluding tl/ so the SDK never sees or overwrites manual TL files.
    work_game = work_dir / "game"
    if work_game.is_dir():
        for src in work_game.rglob("*"):
            rel = src.relative_to(work_game)
            if rel.parts and rel.parts[0].lower() == "tl":
                continue
            dst = stage_game / rel
            if src.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

    # Copy top-level launcher files (.py/.exe) if present.
    if work_dir.is_dir():
        for child in work_dir.iterdir():
            if child.is_file() and child.suffix.lower() in {".py", ".exe"}:
                shutil.copy2(child, work_stage / child.name)

    src_str = str(work_dir)
    stage_str = str(work_stage)
    raw_cmd = template_info.get("command")
    if not isinstance(raw_cmd, (list, tuple)) or not raw_cmd:
        return {
            "ok": False,
            "isolated_template_dir": str(isolated_tl_out),
            "copied_new_files": [],
            "preserved_existing_files": [],
            "returncode": -1,
            "stderr": "Template command is missing or not a safe argument list.",
        }
    stage_cmd = _rewrite_command_for_stage(raw_cmd, source_root=src_str, stage_root=stage_str)
    raw_cwd = str(template_info.get("cwd") or src_str)
    stage_cwd = (
        stage_str
        if os.path.normcase(os.path.normpath(raw_cwd)) == os.path.normcase(os.path.normpath(src_str))
        else raw_cwd
    )

    child_env = dict(os.environ)
    child_env["PYTHONIOENCODING"] = "utf-8"
    child_env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        stage_cmd,
        cwd=stage_cwd,
        env=child_env,
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )

    generated_tl_dir = work_stage / Path(tl_subdir.replace("\\", "/"))
    copied_new: list[str] = []
    preserved_existing: list[str] = []
    if generated_tl_dir.is_dir():
        for src in sorted(
            (p for p in generated_tl_dir.rglob("*.rpy") if p.is_file()),
            key=lambda item: item.relative_to(generated_tl_dir).as_posix().lower(),
        ):
            rel = src.relative_to(generated_tl_dir)
            rel_posix = rel.as_posix()
            # Always keep a full copy in isolated_tl for inspection.
            iso_dst = isolated_tl_out / rel
            iso_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, iso_dst)

            # Copy ONLY brand-new files into live tl_dir; never overwrite existing TL.
            live_dst = tl_dir / rel
            if live_dst.exists():
                preserved_existing.append(rel_posix)
            else:
                live_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, live_dst)
                copied_new.append(rel_posix)

    return {
        "ok": proc.returncode == 0,
        "language": language,
        "isolated_template_dir": str(isolated_tl_out),
        "copied_new_files": copied_new,
        "preserved_existing_files": preserved_existing,
        "returncode": int(proc.returncode),
        "stderr": (proc.stderr or "").strip()[:1000],
    }


def prepare_receipt_path(run_config: prc.ProjectRunConfig) -> Path:
    """Return the per-project ``prepare_receipt.json`` path in isolated logs."""
    return Path(str(run_config.isolation_paths["log_dir"])) / PREPARE_RECEIPT_FILENAME


def _load_prepare_receipt(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict) and data.get("schema_version") == PREPARE_RECEIPT_SCHEMA_VERSION:
            return data
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    return None


def _receipt_matches_source(
    receipt: Mapping[str, Any] | None,
    *,
    project_key: str,
    version_files_digest: str,
    source_inventory_digest: str,
    tl_files_digest: str,
    template_protection: str,
) -> bool:
    if not isinstance(receipt, Mapping):
        return False
    if str(receipt.get("project_key") or "") != project_key:
        return False
    if str(receipt.get("version_files_digest") or "") != version_files_digest:
        return False
    if str(receipt.get("source_inventory_digest") or "") != source_inventory_digest:
        return False
    if str(receipt.get("tl_files_digest") or "") != tl_files_digest:
        return False
    if str(receipt.get("template_protection") or "") != template_protection:
        return False
    return True


def _step_record(
    name: str,
    *,
    billing_class: BillingClass,
    billing_kind: str = "none",
    configured: bool = True,
    status: str,
    reused: bool = False,
    reason: str = "",
    artifact_path: str = "",
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "billing_class": billing_class.value,
        "billing_kind": billing_kind,
        "configured": bool(configured),
        "status": str(status),
        "reused": bool(reused),
        "reason": str(reason or ""),
        "artifact_path": str(artifact_path or ""),
        "details": dict(details or {}),
    }


def _compute_billing_summary(
    steps: Sequence[Mapping[str, Any]],
    *,
    translation_estimate: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    from execution.queue_policy import BILLING_CATEGORY_ORDER, category_for_prepare_step

    offline_steps: list[str] = []
    billable_executed: list[str] = []
    billable_reused: list[str] = []
    billable_skipped: list[str] = []
    cost_by_category: dict[str, dict[str, Any]] = {
        cat: {
            "actual_usd": None,
            "estimated_min_usd": None,
            "estimated_max_usd": None,
            "unknown_cost_steps": 0,
        }
        for cat in BILLING_CATEGORY_ORDER
    }
    for step in steps:
        name = str(step.get("name") or "")
        status = str(step.get("status") or "")
        if step.get("billing_class") == BillingClass.OFFLINE.value:
            offline_steps.append(name)
        else:
            if status == "executed":
                billable_executed.append(name)
                cat_enum = category_for_prepare_step(name)
                if cat_enum is not None:
                    bucket = cost_by_category[cat_enum.value]
                    details = step.get("details") if isinstance(step.get("details"), Mapping) else {}
                    cost = details.get("cost") if isinstance(details.get("cost"), Mapping) else {}
                    raw_actual = cost.get("actual_usd") if cost.get("actual_usd") is not None else cost.get("actual_cost")
                    if isinstance(raw_actual, (int, float)) and not isinstance(raw_actual, bool):
                        bucket["actual_usd"] = (bucket["actual_usd"] or 0.0) + float(raw_actual)
                    else:
                        bucket["unknown_cost_steps"] += 1
                    raw_min = cost.get("estimated_min_usd") if cost.get("estimated_min_usd") is not None else cost.get("estimated_cost_min")
                    raw_max = cost.get("estimated_max_usd") if cost.get("estimated_max_usd") is not None else cost.get("estimated_cost_max")
                    if isinstance(raw_min, (int, float)) and not isinstance(raw_min, bool):
                        bucket["estimated_min_usd"] = (bucket["estimated_min_usd"] or 0.0) + float(raw_min)
                    if isinstance(raw_max, (int, float)) and not isinstance(raw_max, bool):
                        bucket["estimated_max_usd"] = (bucket["estimated_max_usd"] or 0.0) + float(raw_max)
            elif status == "reused":
                billable_reused.append(name)
            elif status in {"skipped_local_only", "disabled"}:
                billable_skipped.append(name)
    out: dict[str, Any] = {
        "offline_steps": offline_steps,
        "billable_executed": billable_executed,
        "billable_reused": billable_reused,
        "billable_skipped": billable_skipped,
        "zero_billable_calls": len(billable_executed) == 0,
        "cost_by_category": cost_by_category,
    }
    if isinstance(translation_estimate, Mapping) and translation_estimate:
        out["translation_estimate"] = dict(translation_estimate)
    return out


def _resolve_feature_flags(
    effective_settings: Mapping[str, Any],
    options: PrepareOptions,
) -> dict[str, bool]:
    prepare_cfg = effective_settings.get("prepare") if isinstance(effective_settings.get("prepare"), Mapping) else {}
    sync_cfg = effective_settings.get("sync") if isinstance(effective_settings.get("sync"), Mapping) else {}
    batch_cfg = effective_settings.get("batch") if isinstance(effective_settings.get("batch"), Mapping) else {}
    sync_pa = sync_cfg.get("project_analysis") if isinstance(sync_cfg.get("project_analysis"), Mapping) else {}
    batch_pa = batch_cfg.get("project_analysis") if isinstance(batch_cfg.get("project_analysis"), Mapping) else {}
    sync_si = sync_cfg.get("source_index") if isinstance(sync_cfg.get("source_index"), Mapping) else {}
    batch_si = batch_cfg.get("source_index") if isinstance(batch_cfg.get("source_index"), Mapping) else {}
    sync_rag = sync_cfg.get("rag") if isinstance(sync_cfg.get("rag"), Mapping) else {}
    batch_rag = batch_cfg.get("rag") if isinstance(batch_cfg.get("rag"), Mapping) else {}

    pa_default = bool(
        batch_pa.get("enabled")
        or sync_pa.get("inject_published_brief")
        or batch_pa.get("inject_published_brief")
    )
    return {
        "keywords": bool(options.enable_keywords) if options.enable_keywords is not None else bool(prepare_cfg.get("sync_keywords", False)),
        "project_analysis": bool(options.enable_project_analysis) if options.enable_project_analysis is not None else pa_default,
        "source_index": bool(options.enable_source_index) if options.enable_source_index is not None else bool(sync_si.get("enabled") or batch_si.get("enabled")),
        "rag": bool(options.enable_rag) if options.enable_rag is not None else bool(sync_rag.get("enabled") or batch_rag.get("enabled")),
    }


def _artifact_exists_for_step(step_entry: Mapping[str, Any]) -> bool:
    artifact = str(step_entry.get("artifact_path") or "").strip()
    if not artifact:
        return False
    return Path(artifact).exists()


def _verify_hashes_unchanged(
    before: Mapping[str, str],
    after: Mapping[str, str],
) -> list[str]:
    changed: list[str] = []
    for rel, digest in before.items():
        if after.get(rel) != digest:
            changed.append(rel)
    for rel in after:
        if rel not in before:
            changed.append(rel)
    return sorted(changed)


def _run_default_context_runner(step_name: str, run_config: prc.ProjectRunConfig) -> dict[str, Any]:
    import gemini_translate_batch as batch

    iso = run_config.isolation_paths
    if step_name == "glossary_keywords":
        res = batch.sync_keyword_candidates(skip_prepare=True)
        return {"artifact_path": str(run_config.assets.get("glossary_file") or ""), "result": res}
    if step_name == "project_analysis_generate":
        from quality_review.project_analysis_llm import run_mapreduce_drafts

        store_dir = str(iso["project_analysis_store_dir"])
        plan = batch.freeze_runtime_routing_plan(
            execution=batch.model_profile.ExecutionStrategy.SYNC,
            required_stages={batch.model_profile.STAGE_PROJECT_ANALYSIS},
        )
        route = plan.routes[batch.model_profile.STAGE_PROJECT_ANALYSIS]
        generate = batch.build_project_analysis_sync_runner(plan, route, single_attempt=False)
        res = run_mapreduce_drafts(store_dir=store_dir, generate=generate)
        return {"artifact_path": store_dir, "result": res}
    if step_name == "source_index":
        res = batch.bootstrap_source_index(skip_prepare=True)
        return {"artifact_path": str(iso["source_index_store_dir"]), "result": res}
    if step_name == "rag":
        res = batch.bootstrap_rag_store(skip_prepare=True)
        return {"artifact_path": str(iso["rag_store_dir"]), "result": res}
    raise ValueError(f"Unsupported context runner step: {step_name}")


def _build_blocked_result(
    *,
    run_config: prc.ProjectRunConfig,
    options: PrepareOptions,
    error_code: str,
    error_message: str,
    steps: list[dict[str, Any]],
    warnings: list[str],
    manual_translations: Mapping[str, Any] | None = None,
    counts: Mapping[str, Any] | None = None,
    isolated_template_dir: str = "",
    receipt_path: Path | None = None,
    updated_run_config_path: str = "",
    preflight: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": PREPARE_RECEIPT_SCHEMA_VERSION,
        "status": ReadinessStatus.BLOCKED.value,
        "readiness": ReadinessStatus.BLOCKED.value,
        "readiness_reason": error_message,
        "error_code": error_code,
        "error_message": error_message,
        "local_only": options.local_only,
        "template_protection": options.template_protection,
        "project": {
            "id": str(run_config.project.get("id") or ""),
            "project_key": str(run_config.project.get("project_key") or ""),
            "project_root": str(run_config.project.get("project_root") or ""),
            "work_dir": str(run_config.project.get("work_dir") or ""),
            "tl_dir": str(run_config.tl_scope.get("tl_dir") or ""),
        },
        "version": dict(run_config.version),
        "counts": dict(counts or {}),
        "manual_translations": dict(manual_translations or {}),
        "steps": list(steps),
        "billing_summary": _compute_billing_summary(
            steps,
            translation_estimate=(
                preflight.get("cost_estimate")
                if isinstance(preflight, Mapping) and isinstance(preflight.get("cost_estimate"), Mapping)
                else None
            ),
        ),
        "artifact_reuse": {
            "receipt_matched": False,
            "reused_steps": [s["name"] for s in steps if s.get("reused")],
        },
        "warnings": list(warnings),
        "prepare_receipt_path": str(receipt_path) if receipt_path else "",
        "updated_run_config_path": updated_run_config_path,
        "isolated_template_dir": isolated_template_dir,
        "preflight": dict(preflight or {}),
    }


def _read_isolated_config_object(
    run_config: prc.ProjectRunConfig,
    runtime_module: Any,
) -> dict[str, Any]:
    cfg_path_raw = str(getattr(runtime_module, "TRANSLATOR_CONFIG", "") or "").strip()
    if cfg_path_raw:
        cfg_path = Path(cfg_path_raw)
        if cfg_path.is_file():
            try:
                return config_store.read_json_object(cfg_path, "translator_config")
            except ValueError:
                pass
    return prc.materialize_isolated_translator_config(run_config)


def run_isolated_renpy_preflight(
    run_config: prc.ProjectRunConfig,
    *,
    runtime_module: Any,
    strategy: str = "sync",
    profile: str = "",
    queue_run: bool = False,
    attempt_timeout_seconds: float | None = None,
) -> preflight_service.PreflightResult:
    """Run the shared preflight service for an isolated Ren'Py project without importing CLI."""
    request = preflight_service.PreflightRequest(
        strategy=str(strategy or "sync").strip() or "sync",
        profile=str(profile or "").strip(),
        queue_run=bool(queue_run),
        attempt_timeout_seconds=attempt_timeout_seconds,
    )
    resolved_strategy = preflight_service.resolve_preflight_strategy(
        requested_strategy=request.strategy,
        model_routing_section=None,
        engine="renpy",
        sugarcube_batch=False,
    )
    if resolved_strategy != "sync":
        raise preflight_service.PreflightError(
            preflight_service.PreflightErrorCode.INVALID_STRATEGY,
            (
                f"Isolated queue preflight only supports strategy 'sync', "
                f"got {resolved_strategy!r}."
            ),
            suggested_action="use_sync_strategy",
            semantic_exit_code=cli_contract.EXIT_USAGE,
            details={"strategy": resolved_strategy},
        )

    def _context_loader(_req: preflight_service.PreflightRequest) -> preflight_service.PreflightContextSnapshot:
        context = runtime_module.prepare_sync_translation_execution_context(
            prepare=False,
            require_provider=False,
            persist_corrected_game_root=False,
            preflight=True,
        )
        config = _read_isolated_config_object(run_config, runtime_module)
        context_sources = {
            "rag": bool(getattr(runtime_module, "SYNC_RAG_ENABLED", False)),
            "source_index": bool(getattr(runtime_module, "SYNC_SOURCE_INDEX_ENABLED", False)),
            "story_memory": bool(getattr(runtime_module, "SYNC_STORY_MEMORY_ENABLED", False)),
            "project_analysis_brief": bool(
                getattr(runtime_module, "SYNC_PROJECT_ANALYSIS_INJECT_PUBLISHED_BRIEF", False)
            ),
            "local_context": {
                "before": int(getattr(runtime_module, "SYNC_CONTEXT_BEFORE", 0) or 0),
                "after": int(getattr(runtime_module, "SYNC_CONTEXT_AFTER", 0) or 0),
            },
            "macro_setting_file": str(
                getattr(runtime_module, "SYNC_MACRO_SETTING_FILE", "") or ""
            ),
        }
        return preflight_service.build_sync_context_snapshot(
            context,
            engine="renpy",
            strategy=resolved_strategy,
            config=config,
            model_routing_section=getattr(runtime_module, "MODEL_ROUTING_CONFIG", None),
            base_dir=str(getattr(runtime_module, "BASE_DIR", "") or ""),
            tl_dir=str(getattr(runtime_module, "TL_DIR", "") or ""),
            target_language=str(
                getattr(runtime_module, "GENERATION_TARGET_LANGUAGE", "") or ""
            ),
            chunk_max_items=int(getattr(runtime_module, "MAX_ITEMS", 0) or 0),
            chunk_max_chars=int(getattr(runtime_module, "MAX_CHARS", 0) or 0),
            max_output_tokens=int(
                getattr(runtime_module, "MAX_OUTPUT_TOKENS", 0) or 0
            ),
            context_sources=context_sources,
            prep_enabled=bool(getattr(runtime_module, "PREP_ENABLED", False)),
            sync_runs_dir=str(run_config.isolation_paths["sync_runs_dir"]),
            isolated_project=run_config.summary_metadata(),
            retrieval_enabled=bool(
                callable(getattr(runtime_module, "sync_plan_retrieval_enabled", None))
                and runtime_module.sync_plan_retrieval_enabled()
            ),
            resolve_analysis_text=getattr(
                runtime_module, "current_sync_analysis_text", None
            ),
        )

    return preflight_service.run_translate_preflight(
        request,
        context_loader=_context_loader,
    )


def _execute_prepare_in_scope(
    run_config: prc.ProjectRunConfig,
    *,
    options: PrepareOptions,
    context_runners: Mapping[str, Callable[..., Any]] | None,
    preflight_fn: Callable[[], Mapping[str, Any]] | None,
) -> dict[str, Any]:
    import translator_runtime as legacy

    steps: list[dict[str, Any]] = []
    warnings: list[str] = []
    isolated_template_dir = ""
    updated_run_config_path = ""
    receipt_file = prepare_receipt_path(run_config)

    # 1. Refuse untrusted custom / shell commands before touching disk or spawning subprocesses.
    violations = detect_untrusted_prepare_commands(run_config.effective_settings)
    if violations:
        fields = ", ".join(v["field"] for v in violations)
        steps.append(
            _step_record(
                "custom_command_policy",
                billing_class=BillingClass.OFFLINE,
                status="blocked",
                reason=f"Untrusted prepare command(s) rejected: {fields}",
                details={"violations": violations},
            )
        )
        return _build_blocked_result(
            run_config=run_config,
            options=options,
            error_code=PREPARE_UNTRUSTED_CUSTOM_COMMAND,
            error_message=f"Refused untrusted prepare command setting(s): {fields}.",
            steps=steps,
            warnings=warnings,
            receipt_path=receipt_file,
        )
    steps.append(
        _step_record(
            "custom_command_policy",
            billing_class=BillingClass.OFFLINE,
            status="executed",
            reason="no_custom_commands",
        )
    )

    project_root = Path(str(run_config.project["project_root"]))
    work_dir = Path(str(run_config.project["work_dir"]))
    tl_subdir = str(run_config.tl_scope["tl_subdir"])
    tl_dir = Path(str(run_config.tl_scope["tl_dir"]))
    include_files = tuple(run_config.tl_scope.get("include_files") or ())
    include_prefixes = tuple(run_config.tl_scope.get("include_prefixes") or ())
    orig_dir_str = str(run_config.project.get("original_game_dir") or "")
    orig_dir = Path(orig_dir_str) if orig_dir_str else None
    prepare_cfg = (
        run_config.effective_settings.get("prepare")
        if isinstance(run_config.effective_settings.get("prepare"), Mapping)
        else {}
    )
    prep_enabled = bool(prepare_cfg.get("enabled", True))
    unpack_rpa_enabled = bool(prepare_cfg.get("unpack_rpa", True))
    gen_template_enabled = bool(prepare_cfg.get("generate_template", True))
    refresh_existing = bool(prepare_cfg.get("refresh_existing_template", True))
    prep_language = str(prepare_cfg.get("language") or getattr(legacy, "PREP_LANGUAGE", "schinese") or "schinese")
    target_language = str(getattr(legacy, "GENERATION_TARGET_LANGUAGE", "") or prep_language)

    # 2. Snapshot original/game to prove zero mutation.
    orig_before = hash_directory_files(orig_dir) if orig_dir and orig_dir.is_dir() else {}

    # 3. Inspect version/work and bootstrap work copy when missing.
    has_work_content = _work_dir_has_game_content(work_dir, tl_dir)
    if not has_work_content:
        if orig_dir and orig_dir.is_dir():
            boot = legacy.bootstrap_work_from_original(
                save_game_root=False,
                refresh_runtime_paths=True,
                base_dir=str(work_dir),
            )
            if boot.get("status") == "failed":
                msg = str(boot.get("message") or "bootstrap-work failed.")
                steps.append(
                    _step_record(
                        "bootstrap_work",
                        billing_class=BillingClass.OFFLINE,
                        status="blocked",
                        reason=msg,
                    )
                )
                return _build_blocked_result(
                    run_config=run_config,
                    options=options,
                    error_code=PREPARE_WORK_MISSING_NO_ORIGINAL,
                    error_message=msg,
                    steps=steps,
                    warnings=warnings,
                    receipt_path=receipt_file,
                )
            steps.append(
                _step_record(
                    "bootstrap_work",
                    billing_class=BillingClass.OFFLINE,
                    status="executed",
                    reason=str(boot.get("message") or "bootstrapped_from_original"),
                    details={"files_copied": int(boot.get("files_copied") or 0)},
                )
            )
        else:
            msg = f"work/game is missing and original/game was not found under {project_root}."
            steps.append(
                _step_record(
                    "bootstrap_work",
                    billing_class=BillingClass.OFFLINE,
                    status="blocked",
                    reason=msg,
                )
            )
            return _build_blocked_result(
                run_config=run_config,
                options=options,
                error_code=PREPARE_WORK_MISSING_NO_ORIGINAL,
                error_message=msg,
                steps=steps,
                warnings=warnings,
                receipt_path=receipt_file,
            )
    else:
        steps.append(
            _step_record(
                "bootstrap_work",
                billing_class=BillingClass.OFFLINE,
                status="reused",
                reused=True,
                reason="work_already_exists",
            )
        )

    # Ensure runtime paths point to work_dir after potential bootstrap.
    legacy._apply_game_root(str(work_dir))

    # 4. Trusted script preparation (copy loose scripts + built-in RPA extraction only).
    work_game_dir = work_dir / "game"
    source_game_dir = orig_dir if orig_dir and orig_dir.is_dir() else work_game_dir
    copied_scripts = 0
    extracted_scripts = 0
    if source_game_dir.is_dir() and os.path.normcase(str(source_game_dir)) != os.path.normcase(str(work_game_dir)):
        work_game_dir.mkdir(parents=True, exist_ok=True)
        copied_scripts = int(legacy._copy_script_sources(str(source_game_dir), str(work_game_dir)) or 0)
    if unpack_rpa_enabled and not _has_non_tl_scripts(work_game_dir):
        archives: list[str] = []
        for scan_dir in (source_game_dir, work_game_dir):
            if scan_dir.is_dir():
                for arc in legacy._list_rpa_files(str(scan_dir)):
                    if arc not in archives:
                        archives.append(arc)
        if archives:
            budget = legacy.RpaExtractionBudget(legacy.DEFAULT_RPA_LIMITS.max_total_extraction_bytes)
            for arc in archives:
                try:
                    extracted_scripts += int(
                        legacy._extract_rpa_scripts(
                            arc,
                            str(work_game_dir),
                            extraction_budget=budget,
                        )
                        or 0
                    )
                except Exception as exc:
                    warnings.append(f"Failed to unpack archive '{os.path.basename(arc)}': {exc}")
    if copied_scripts > 0 or extracted_scripts > 0:
        steps.append(
            _step_record(
                "script_prepare",
                billing_class=BillingClass.OFFLINE,
                status="executed",
                reason="trusted_script_prepare_completed",
                details={"copied_scripts": copied_scripts, "extracted_rpa_scripts": extracted_scripts},
            )
        )
    else:
        steps.append(
            _step_record(
                "script_prepare",
                billing_class=BillingClass.OFFLINE,
                status="reused",
                reused=True,
                reason="scripts_already_present",
            )
        )

    # 5. Inspect existing TL state and apply template protection & repeat-run reuse.
    tl_before = inspect_tl_state(
        work_dir,
        tl_dir,
        tl_subdir=tl_subdir,
        target_language=target_language,
        include_files=include_files,
        include_prefixes=include_prefixes,
    )
    preexisting_tl_hashes = dict(tl_before["file_digests"])
    manual_info: dict[str, Any] = {
        "has_manual_translations": bool(tl_before["has_manual_translations"]),
        "translated_count": int(tl_before["translated_count"]),
        "translated_files": list(tl_before["translated_files"]),
        "protection_action": "none",
    }

    layout_pre_tpl = prc.detect_and_validate_renpy_layout(project_root, tl_subdir=tl_subdir)
    live_pre_tpl = prc.compute_project_snapshot(
        layout_pre_tpl,
        include_files=include_files,
        include_prefixes=include_prefixes,
        fallback_version=str(run_config.version.get("value") or "")
        if run_config.version.get("source") == "registry"
        else "",
    )
    prev_receipt = _load_prepare_receipt(receipt_file)
    receipt_matched = _receipt_matches_source(
        prev_receipt,
        project_key=str(run_config.project["project_key"]),
        version_files_digest=str(live_pre_tpl["version_files_digest"]),
        source_inventory_digest=str(live_pre_tpl["source_inventory_digest"]),
        tl_files_digest=str(live_pre_tpl["tl_files_digest"]),
        template_protection=options.template_protection,
    )
    prev_steps_by_name = {
        str(s.get("name") or ""): s
        for s in (prev_receipt.get("steps") or ())
        if isinstance(s, Mapping)
    } if receipt_matched and prev_receipt else {}

    prev_tpl_ok = bool(
        receipt_matched
        and prev_steps_by_name.get("generate_template", {}).get("status") in {"executed", "reused"}
    )

    if tl_before["has_existing_tl"] and prev_tpl_ok:
        manual_info["protection_action"] = "reused_matching_receipt"
        steps.append(
            _step_record(
                "generate_template",
                billing_class=BillingClass.OFFLINE,
                status="reused",
                reused=True,
                reason="matching_prepare_receipt",
            )
        )
    elif not tl_before["has_existing_tl"]:
        if not prep_enabled or not gen_template_enabled:
            msg = "No TL template exists and prepare/generate_template is disabled."
            steps.append(
                _step_record(
                    "generate_template",
                    billing_class=BillingClass.OFFLINE,
                    status="blocked",
                    reason=msg,
                )
            )
            return _build_blocked_result(
                run_config=run_config,
                options=options,
                error_code=PREPARE_TEMPLATE_DISABLED,
                error_message=msg,
                steps=steps,
                warnings=warnings,
                manual_translations=manual_info,
                receipt_path=receipt_file,
            )
        template_info = legacy.get_prepare_template_command_info(str(source_game_dir))
        if template_info.get("kind") == "custom":
            msg = "Custom template command is forbidden in batch queue execution."
            steps.append(
                _step_record(
                    "generate_template",
                    billing_class=BillingClass.OFFLINE,
                    status="blocked",
                    reason=msg,
                )
            )
            return _build_blocked_result(
                run_config=run_config,
                options=options,
                error_code=PREPARE_UNTRUSTED_CUSTOM_COMMAND,
                error_message=msg,
                steps=steps,
                warnings=warnings,
                manual_translations=manual_info,
                receipt_path=receipt_file,
            )
        if not template_info.get("available"):
            msg = str(template_info.get("reason") or "Ren'Py SDK or game launcher was not found.")
            steps.append(
                _step_record(
                    "generate_template",
                    billing_class=BillingClass.OFFLINE,
                    status="blocked",
                    reason=msg,
                )
            )
            return _build_blocked_result(
                run_config=run_config,
                options=options,
                error_code=PREPARE_SDK_MISSING,
                error_message=msg,
                steps=steps,
                warnings=warnings,
                manual_translations=manual_info,
                receipt_path=receipt_file,
            )
        ok = legacy._run_prepare_command(
            template_info["command"],
            template_info["cwd"],
            "Generate tl template",
        )
        tl_after_gen = inspect_tl_state(
            work_dir,
            tl_dir,
            tl_subdir=tl_subdir,
            target_language=target_language,
            include_files=include_files,
            include_prefixes=include_prefixes,
        )
        if not ok or not tl_after_gen["has_existing_tl"]:
            msg = "Template generation failed and no TL files were produced."
            steps.append(
                _step_record(
                    "generate_template",
                    billing_class=BillingClass.OFFLINE,
                    status="blocked",
                    reason=msg,
                )
            )
            return _build_blocked_result(
                run_config=run_config,
                options=options,
                error_code=PREPARE_TEMPLATE_GENERATION_FAILED,
                error_message=msg,
                steps=steps,
                warnings=warnings,
                manual_translations=manual_info,
                receipt_path=receipt_file,
            )
        steps.append(
            _step_record(
                "generate_template",
                billing_class=BillingClass.OFFLINE,
                status="executed",
                reason="generated_new_tl_template",
                details={"tl_rpy_count": int(tl_after_gen["tl_rpy_count"])},
            )
        )
    elif not tl_before["has_manual_translations"]:
        if not refresh_existing or not prep_enabled or not gen_template_enabled:
            steps.append(
                _step_record(
                    "generate_template",
                    billing_class=BillingClass.OFFLINE,
                    status="reused",
                    reused=True,
                    reason="existing_tl_reused",
                )
            )
        else:
            template_info = legacy.get_prepare_template_command_info(str(source_game_dir))
            if not template_info.get("available"):
                steps.append(
                    _step_record(
                        "generate_template",
                        billing_class=BillingClass.OFFLINE,
                        status="reused",
                        reused=True,
                        reason="existing_tl_reused_sdk_missing",
                    )
                )
            else:
                ok = legacy._run_prepare_command(
                    template_info["command"],
                    template_info["cwd"],
                    "Refresh tl template",
                )
                if not ok:
                    warnings.append("Template refresh failed; continuing with existing TL files.")
                steps.append(
                    _step_record(
                        "generate_template",
                        billing_class=BillingClass.OFFLINE,
                        status="executed" if ok else "reused",
                        reused=not ok,
                        reason="refreshed_existing_tl" if ok else "existing_tl_reused_after_refresh_failure",
                    )
                )
    else:
        # Existing manual translations detected: enforce template protection policy.
        translated_count = int(tl_before["translated_count"])
        if not refresh_existing or not prep_enabled or not gen_template_enabled:
            manual_info["protection_action"] = "preserved_existing_tl"
            steps.append(
                _step_record(
                    "generate_template",
                    billing_class=BillingClass.OFFLINE,
                    status="reused",
                    reused=True,
                    reason="preserved_existing_manual_tl",
                )
            )
        elif options.template_protection == TemplateProtectionMode.BLOCK.value:
            manual_info["protection_action"] = "blocked_overwrite_risk"
            msg = (
                f"Existing manual translations ({translated_count} entries) would be at risk "
                "during template refresh; blocked by template_protection=block."
            )
            steps.append(
                _step_record(
                    "generate_template",
                    billing_class=BillingClass.OFFLINE,
                    status="blocked",
                    reason=msg,
                )
            )
            return _build_blocked_result(
                run_config=run_config,
                options=options,
                error_code=PREPARE_TEMPLATE_OVERWRITE_RISK,
                error_message=msg,
                steps=steps,
                warnings=warnings,
                manual_translations=manual_info,
                receipt_path=receipt_file,
            )
        else:
            template_info = legacy.get_prepare_template_command_info(str(source_game_dir))
            if not template_info.get("available"):
                manual_info["protection_action"] = "preserved_existing_tl_sdk_missing"
                steps.append(
                    _step_record(
                        "generate_template",
                        billing_class=BillingClass.OFFLINE,
                        status="reused",
                        reused=True,
                        reason="preserved_existing_manual_tl_sdk_missing",
                    )
                )
            else:
                staging_root = Path(str(run_config.isolation_paths["log_dir"])) / "prepare_staging" / _stamp_compact()
                iso_res = _run_isolated_template_generation(
                    work_dir,
                    tl_dir,
                    tl_subdir,
                    staging_root=staging_root,
                    template_info=template_info,
                    language=prep_language,
                )
                isolated_template_dir = str(iso_res.get("isolated_template_dir") or "")
                manual_info["protection_action"] = "isolated_generation"
                if not iso_res.get("ok"):
                    warnings.append(
                        f"Isolated template generation exited with code {iso_res.get('returncode')}; "
                        "existing manual translations preserved."
                    )
                steps.append(
                    _step_record(
                        "generate_template",
                        billing_class=BillingClass.OFFLINE,
                        status="executed" if iso_res.get("ok") else "reused",
                        reused=not bool(iso_res.get("ok")),
                        reason="isolated_generation_preserved_manual_tl",
                        artifact_path=isolated_template_dir,
                        details={
                            "copied_new_files": iso_res.get("copied_new_files") or [],
                            "preserved_existing_files": iso_res.get("preserved_existing_files") or [],
                        },
                    )
                )

    # Verify pre-existing manual TL files were never modified or deleted.
    if tl_before["has_manual_translations"]:
        mutated_tl = [
            rel
            for rel, expected in preexisting_tl_hashes.items()
            if (not (tl_dir / rel).is_file()) or atomic_io.file_sha256(tl_dir / rel) != expected
        ]
        if mutated_tl:
            msg = f"Existing manual TL file(s) changed unexpectedly: {', '.join(sorted(mutated_tl))}"
            return _build_blocked_result(
                run_config=run_config,
                options=options,
                error_code=PREPARE_MANUAL_TL_MUTATED,
                error_message=msg,
                steps=steps,
                warnings=warnings,
                manual_translations=manual_info,
                isolated_template_dir=isolated_template_dir,
                receipt_path=receipt_file,
            )

    # 6. Feature flags and offline project_analysis_structure step.
    flags = _resolve_feature_flags(run_config.effective_settings, options)
    runners = dict(context_runners or {})
    pa_store_dir = str(run_config.isolation_paths["project_analysis_store_dir"])

    if flags["project_analysis"]:
        prev_pa_struct = prev_steps_by_name.get("project_analysis_structure")
        if prev_pa_struct and prev_pa_struct.get("status") in {"executed", "reused"} and _artifact_exists_for_step(prev_pa_struct):
            steps.append(
                _step_record(
                    "project_analysis_structure",
                    billing_class=BillingClass.OFFLINE,
                    status="reused",
                    reused=True,
                    reason="matching_prepare_receipt",
                    artifact_path=str(prev_pa_struct.get("artifact_path") or pa_store_dir),
                )
            )
        else:
            try:
                if "project_analysis_structure" in runners:
                    runners["project_analysis_structure"](run_config)
                else:
                    from quality_review.project_analysis_generate import build_structure_drafts

                    build_structure_drafts(store_dir=pa_store_dir, base_dir=str(work_dir))
                steps.append(
                    _step_record(
                        "project_analysis_structure",
                        billing_class=BillingClass.OFFLINE,
                        status="executed",
                        reason="structure_drafts_built",
                        artifact_path=pa_store_dir,
                    )
                )
            except Exception as exc:
                warnings.append(f"Offline project analysis structure build skipped: {exc}")
                steps.append(
                    _step_record(
                        "project_analysis_structure",
                        billing_class=BillingClass.OFFLINE,
                        status="failed_nonfatal",
                        reason=str(exc),
                        artifact_path=pa_store_dir,
                    )
                )
    else:
        steps.append(
            _step_record(
                "project_analysis_structure",
                billing_class=BillingClass.OFFLINE,
                configured=False,
                status="disabled",
                reason="not_configured",
            )
        )

    # 7. Optional billable context steps (strictly skipped in local_only mode).
    billable_specs = (
        ("glossary_keywords", flags["keywords"], "model", str(run_config.assets.get("glossary_file") or "")),
        ("project_analysis_generate", flags["project_analysis"], "model", pa_store_dir),
        ("source_index", flags["source_index"], "embedding", str(run_config.isolation_paths["source_index_store_dir"])),
        ("rag", flags["rag"], "embedding", str(run_config.isolation_paths["rag_store_dir"])),
    )
    for step_name, is_enabled, billing_kind, default_artifact in billable_specs:
        if not is_enabled:
            steps.append(
                _step_record(
                    step_name,
                    billing_class=BillingClass.BILLABLE,
                    billing_kind=billing_kind,
                    configured=False,
                    status="disabled",
                    reason="not_configured",
                )
            )
            continue
        prev_step = prev_steps_by_name.get(step_name)
        if prev_step and prev_step.get("status") in {"executed", "reused"} and _artifact_exists_for_step(prev_step):
            steps.append(
                _step_record(
                    step_name,
                    billing_class=BillingClass.BILLABLE,
                    billing_kind=billing_kind,
                    status="reused",
                    reused=True,
                    reason="matching_prepare_receipt",
                    artifact_path=str(prev_step.get("artifact_path") or default_artifact),
                )
            )
            continue
        if options.local_only:
            steps.append(
                _step_record(
                    step_name,
                    billing_class=BillingClass.BILLABLE,
                    billing_kind=billing_kind,
                    status="skipped_local_only",
                    reason="local_only_mode_zero_model_or_embedding_requests",
                    artifact_path=default_artifact,
                )
            )
            continue
        try:
            runner = runners.get(step_name)
            res = runner(run_config) if runner is not None else _run_default_context_runner(step_name, run_config)
            artifact = default_artifact
            step_details: dict[str, Any] = {}
            if isinstance(res, Mapping):
                if str(res.get("artifact_path") or "").strip():
                    artifact = str(res["artifact_path"])
                raw_cost = res.get("cost")
                if not isinstance(raw_cost, Mapping) and isinstance(res.get("result"), Mapping):
                    inner = res["result"]
                    if isinstance(inner.get("cost"), Mapping):
                        raw_cost = inner["cost"]
                    elif isinstance(inner.get("usage"), Mapping):
                        raw_cost = inner["usage"]
                if isinstance(raw_cost, Mapping):
                    cost_entry: dict[str, Any] = {}
                    for k in (
                        "actual_usd",
                        "actual_cost",
                        "estimated_min_usd",
                        "estimated_max_usd",
                        "estimated_cost_min",
                        "estimated_cost_max",
                        "input_tokens",
                        "output_tokens",
                        "total_tokens",
                        "pricing_status",
                        "currency",
                    ):
                        if k in raw_cost and raw_cost[k] is not None:
                            cost_entry[k] = raw_cost[k]
                    if cost_entry:
                        step_details["cost"] = cost_entry
            steps.append(
                _step_record(
                    step_name,
                    billing_class=BillingClass.BILLABLE,
                    billing_kind=billing_kind,
                    status="executed",
                    reason="billable_context_step_completed",
                    artifact_path=artifact,
                    details=step_details,
                )
            )
        except Exception as exc:
            msg = f"Billable context step '{step_name}' failed: {exc}"
            steps.append(
                _step_record(
                    step_name,
                    billing_class=BillingClass.BILLABLE,
                    billing_kind=billing_kind,
                    status="blocked",
                    reason=msg,
                    artifact_path=default_artifact,
                )
            )
            return _build_blocked_result(
                run_config=run_config,
                options=options,
                error_code=PREPARE_BILLABLE_STEP_FAILED,
                error_message=msg,
                steps=steps,
                warnings=warnings,
                manual_translations=manual_info,
                isolated_template_dir=isolated_template_dir,
                receipt_path=receipt_file,
            )

    # 8. Translate preflight (offline readiness judgment via shared service).
    try:
        if preflight_fn is not None:
            raw_preflight = preflight_fn()
        else:
            raw_preflight = run_isolated_renpy_preflight(
                run_config,
                runtime_module=legacy,
                strategy=options.strategy,
                profile=os.getenv("REN_QUEUE_PROFILE", ""),
                queue_run=False,
            )
        preflight_payload = (
            dict(raw_preflight.to_payload())
            if isinstance(raw_preflight, preflight_service.PreflightResult)
            else (
                dict(raw_preflight.to_payload())
                if hasattr(raw_preflight, "to_payload") and callable(raw_preflight.to_payload)
                else dict(raw_preflight or {})
            )
        )
    except Exception as exc:
        msg = f"translate-preflight failed: {exc}"
        steps.append(
            _step_record(
                "translate_preflight",
                billing_class=BillingClass.OFFLINE,
                status="blocked",
                reason=msg,
            )
        )
        return _build_blocked_result(
            run_config=run_config,
            options=options,
            error_code=PREPARE_PREFLIGHT_FAILED,
            error_message=msg,
            steps=steps,
            warnings=warnings,
            manual_translations=manual_info,
            isolated_template_dir=isolated_template_dir,
            receipt_path=receipt_file,
        )

    if isinstance(preflight_payload.get("cost"), Mapping):
        preflight_payload["cost_estimate"] = preflight_payload["cost"]
    decision = queue_policy.evaluate_queue_prepare_preflight(
        preflight_payload,
        local_only=options.local_only,
        require_credentials=options.require_credentials,
        fallback_error_code=PREPARE_PREFLIGHT_FAILED,
    )
    warnings.extend(decision.warnings)
    counts = dict(preflight_payload.get("counts") or {})
    pending_items = decision.pending_items
    coverage_completion = decision.coverage_completion
    readiness = ReadinessStatus(decision.status)
    readiness_reason = decision.readiness_reason
    error_code = decision.error_code
    error_message = decision.error_message

    steps.append(
        _step_record(
            "translate_preflight",
            billing_class=BillingClass.OFFLINE,
            status="executed" if readiness is not ReadinessStatus.BLOCKED else "blocked",
            reason=readiness_reason,
            details={"pending_items": pending_items, "coverage_completion": coverage_completion},
        )
    )

    # 9. Verify original/game and pre-existing manual TL files are strictly unchanged.
    if orig_dir and orig_dir.is_dir():
        orig_after = hash_directory_files(orig_dir)
        mutated_orig = _verify_hashes_unchanged(orig_before, orig_after)
        if mutated_orig:
            msg = f"original/game mutated during prepare: {', '.join(mutated_orig)}"
            return _build_blocked_result(
                run_config=run_config,
                options=options,
                error_code=PREPARE_ORIGINAL_MUTATED,
                error_message=msg,
                steps=steps,
                warnings=warnings,
                manual_translations=manual_info,
                counts=counts,
                isolated_template_dir=isolated_template_dir,
                receipt_path=receipt_file,
                preflight=preflight_payload,
            )

    if tl_before["has_manual_translations"]:
        mutated_tl = [
            rel
            for rel, expected in preexisting_tl_hashes.items()
            if (not (tl_dir / rel).is_file()) or atomic_io.file_sha256(tl_dir / rel) != expected
        ]
        if mutated_tl:
            msg = f"Existing manual TL file(s) mutated during prepare: {', '.join(sorted(mutated_tl))}"
            return _build_blocked_result(
                run_config=run_config,
                options=options,
                error_code=PREPARE_MANUAL_TL_MUTATED,
                error_message=msg,
                steps=steps,
                warnings=warnings,
                manual_translations=manual_info,
                counts=counts,
                isolated_template_dir=isolated_template_dir,
                receipt_path=receipt_file,
                preflight=preflight_payload,
            )

    # 10. Refresh ProjectRunConfig snapshot if work/ or tl/ changed.
    updated_cfg, cfg_changed = prc.refresh_project_run_config_snapshot(run_config)
    if cfg_changed:
        cfg_out = (
            Path(str(run_config.isolation_paths["log_dir"]))
            / "run_configs"
            / f"prepared-{updated_cfg.snapshot['digest'][:12]}.json"
        )
        updated_run_config_path = str(prc.write_project_run_config(updated_cfg, cfg_out))
    live_snapshot = updated_cfg.snapshot

    # 11. Persist prepare_receipt.json for repeat-run artifact reuse.
    receipt_payload = {
        "schema_version": PREPARE_RECEIPT_SCHEMA_VERSION,
        "generated_at": _utc_now_iso(),
        "project_key": str(updated_cfg.project["project_key"]),
        "version_files_digest": str(live_snapshot.get("version_files_digest") or ""),
        "source_inventory_digest": str(live_snapshot.get("source_inventory_digest") or ""),
        "tl_files_digest": str(live_snapshot.get("tl_files_digest") or ""),
        "template_protection": options.template_protection,
        "local_only": options.local_only,
        "readiness": readiness.value,
        "readiness_reason": readiness_reason,
        "steps": steps,
    }
    receipt_file.parent.mkdir(parents=True, exist_ok=True)
    atomic_io.atomic_write_json(str(receipt_file), receipt_payload, ensure_ascii=False, indent=2)

    return {
        "schema_version": PREPARE_RECEIPT_SCHEMA_VERSION,
        "status": readiness.value,
        "readiness": readiness.value,
        "readiness_reason": readiness_reason,
        "error_code": error_code,
        "error_message": error_message,
        "local_only": options.local_only,
        "template_protection": options.template_protection,
        "project": {
            "id": str(updated_cfg.project.get("id") or ""),
            "project_key": str(updated_cfg.project.get("project_key") or ""),
            "project_root": str(updated_cfg.project.get("project_root") or ""),
            "work_dir": str(updated_cfg.project.get("work_dir") or ""),
            "tl_dir": str(updated_cfg.tl_scope.get("tl_dir") or ""),
        },
        "version": dict(updated_cfg.version),
        "counts": counts,
        "manual_translations": manual_info,
        "steps": steps,
        "billing_summary": _compute_billing_summary(
            steps,
            translation_estimate=(
                preflight_payload.get("cost_estimate")
                if isinstance(preflight_payload.get("cost_estimate"), Mapping)
                else None
            ),
        ),
        "artifact_reuse": {
            "receipt_matched": receipt_matched,
            "reused_steps": [s["name"] for s in steps if s.get("reused")],
        },
        "warnings": warnings,
        "prepare_receipt_path": str(receipt_file),
        "updated_run_config_path": updated_run_config_path,
        "isolated_template_dir": isolated_template_dir,
        "preflight": preflight_payload,
    }


def run_project_prepare(
    run_config: prc.ProjectRunConfig,
    *,
    options: PrepareOptions | None = None,
    context_runners: Mapping[str, Callable[..., Any]] | None = None,
    preflight_fn: Callable[[], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run P3 preprocessing, template protection, and readiness checks for one Ren'Py project."""
    import translator_runtime as legacy

    resolved_options = options or PrepareOptions()
    if getattr(legacy, "_ISOLATED_PROJECT_RUN_ACTIVE", False):
        return _execute_prepare_in_scope(
            run_config,
            options=resolved_options,
            context_runners=context_runners,
            preflight_fn=preflight_fn,
        )

    import gemini_translate_batch as batch

    with batch._isolated_project_execution_scope(run_config):
        legacy.load_translator_settings(persist_corrected_game_root=False)
        legacy.load_glossary()
        batch.load_batch_settings(tolerate_routing_errors=True)
        return _execute_prepare_in_scope(
            run_config,
            options=resolved_options,
            context_runners=context_runners,
            preflight_fn=preflight_fn,
        )
