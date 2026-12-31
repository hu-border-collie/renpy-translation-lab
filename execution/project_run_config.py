"""Isolated per-project run configuration for explicit Ren'Py CLI execution.

This module implements issue #717 (Queue P1): binding one Ren'Py project,
version, work directory, TL scope, isolated log/store directories, snapshot
digest, and credential **references** into a verifiable, self-contained
:class:`ProjectRunConfig`.

Key invariants:
- Explicit target selection never falls back to global ``game_root`` or
  ``GAME_ROOT`` / ``SA_GAME_ROOT`` environment variables.
- Global ``translator_config.json`` is read-only and never mutated.
- Identically named projects under different directories get collision-proof
  ``project_key`` values derived from the normalized canonical path.
- Credentials are stored as references only; inline secret values are refused.
- Writeback commands are forbidden under isolated Ren'Py execution (#716).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Mapping, Sequence
import uuid

from engine_adapters.project_config import detect_project_material
from execution import games_registry
from foundation import atomic_io, cli_contract, config_store
from foundation.project_asset_paths import canonical_abs_path
from foundation.project_context_settings import apply_project_context_settings_to_config
from foundation.runtime_config_values import (
    coerce_normalized_rel_path_set,
    normalize_rel_path,
)
from providers import model_usage_ledger

SCHEMA_VERSION = 1
RUN_CONFIG_KIND = "renpy_project_run_config"
DEFAULT_TL_SUBDIR = "game/tl/schinese"
DEFAULT_CONTEXT_STORAGE_GAME_DIR_NAME = "translation_context"
DEFAULT_ISOLATION_SUBDIR = os.path.join("logs", "projects")

ISOLATED_RENPY_ALLOWED_COMMANDS = frozenset(
    {
        "doctor",
        "translate-preflight",
        "coverage-status",
        "bootstrap-work",
        "generate-template",
        "queue-prepare",
        "queue-translate",
        "queue-check",
        "bootstrap-rag",
        "bootstrap-source-index",
        "sync-keywords",
        "project-analysis-build-structure",
        "project-analysis-ingest-keywords",
        "project-analysis-generate",
        "project-analysis-publish",
        "project-analysis-status",
        "sync-start",
        "sync-status",
        "sync-resume",
        "sync-cancel",
        "sync-pause",
        "sync-derive",
        "check",
        "usage-report",
    }
)

FORBIDDEN_WRITEBACK_COMMANDS = frozenset(
    {
        "apply",
        "apply-revisions",
        "work-apply",
        "work-preview",
        "sync-revisions",
        "repair",
    }
)

ERROR_TARGET_CONFLICT = "PROJECT_TARGET_CONFLICT"
ERROR_TARGET_INVALID = "PROJECT_TARGET_INVALID"
ERROR_ENGINE_MISMATCH = "PROJECT_ENGINE_MISMATCH"
ERROR_SNAPSHOT_CHANGED = "PROJECT_SNAPSHOT_CHANGED"
ERROR_RUN_CONFIG_INVALID = "PROJECT_RUN_CONFIG_INVALID"
ERROR_WRITEBACK_FORBIDDEN = "QUEUE_WRITEBACK_FORBIDDEN"
ERROR_TARGET_NOT_SUPPORTED = "PROJECT_TARGET_NOT_SUPPORTED"

_FORBIDDEN_SECRET_KEY_NAMES = frozenset(
    {
        "api_keys",
        "api_key",
        "secret",
        "secret_key",
        "access_token",
        "private_key",
        "password",
        "authorization",
    }
)
_SAFE_SECRET_METADATA_KEYS = frozenset(
    {
        "api_keys_file",
        "api_key_env",
        "embedding_api_key_env",
        "credential_ref",
        "credential_refs",
    }
)
_RENPY_SCRIPT_EXTENSIONS = frozenset({".rpy", ".rpyc", ".rpym", ".rpymc", ".rpa"})
_FULL_HASH_EXTENSIONS = frozenset({".rpy", ".rpym"})
_LARGE_FILE_EDGE_BYTES = 64 * 1024
_VERSION_FILE_CANDIDATES = (
    ("original", "game", "build_info.json"),
    ("original", "game", "cache", "build_info.json"),
    ("work", "game", "build_info.json"),
    ("work", "game", "cache", "build_info.json"),
    ("build", "build_info.json"),
    ("build", "game", "cache", "build_info.json"),
    ("original", "game", "options.rpy"),
    ("work", "game", "options.rpy"),
)


class ProjectRunConfigError(ValueError):
    """Structured error raised when resolving, validating, or running an isolated target."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        suggested_action: str = "inspect_project_target",
        semantic_exit_code: int = cli_contract.EXIT_BLOCKED,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(str(message))
        self.code = str(code)
        self.suggested_action = str(suggested_action)
        self.semantic_exit_code = int(semantic_exit_code)
        self.details = dict(details or {})

    def to_machine_error(self) -> cli_contract.MachineContractError:
        """Convert this error into the CLI machine-contract refusal."""
        return cli_contract.MachineContractError(
            str(self),
            code_name=self.code,
            suggested_action=self.suggested_action,
            semantic_exit_code=self.semantic_exit_code,
            details=self.details,
        )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_canonical(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _tool_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_translator_config_path() -> Path:
    return _tool_root() / "translator_config.json"


def _default_api_keys_path() -> Path:
    return _tool_root() / "api_keys.json"


def _default_isolation_root() -> Path:
    return _tool_root() / DEFAULT_ISOLATION_SUBDIR


def _slugify(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", str(text or "")).strip("-._").lower()
    return slug or "project"


def canonical_project_key(project_root: Path | str, name: str = "") -> str:
    """Return a collision-proof key derived from normalized canonical ``project_root``.

    Two identically named projects located in different parent directories
    always yield distinct keys so logs, durable runs, and context stores never
    collide.
    """
    canonical = canonical_abs_path(project_root)
    if not canonical:
        raise ProjectRunConfigError(
            "project_root is required to derive project_key.",
            code=ERROR_TARGET_INVALID,
            suggested_action="pass_valid_project_root",
        )
    normalized = os.path.normcase(canonical)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]
    label = name or Path(canonical).name
    return f"{_slugify(label)}-{digest}"


def _is_non_empty_secret_value(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return any(
            (isinstance(item, str) and bool(item.strip())) or bool(item)
            for item in value
        )
    return False


def assert_no_inline_secrets(payload: Any, *, field_path: str = "") -> None:
    """Recursively reject inline secret values in run-config payloads.

    Safe reference keys (``api_keys_file``, ``api_key_env``,
    ``embedding_api_key_env``, ``credential_ref``, ``credential_refs``) and the
    boolean policy object ``rotation.api_key`` (``{"enabled": bool}``) are
    explicitly permitted.
    """
    if isinstance(payload, Mapping):
        for raw_key, value in payload.items():
            key = str(raw_key)
            key_lower = key.lower()
            child_path = f"{field_path}.{key}" if field_path else key
            if key_lower in _SAFE_SECRET_METADATA_KEYS:
                continue
            if key_lower in _FORBIDDEN_SECRET_KEY_NAMES:
                # Permit rotation.api_key policy mapping {"enabled": bool}
                if (
                    key_lower == "api_key"
                    and field_path.endswith("rotation")
                    and isinstance(value, Mapping)
                ):
                    assert_no_inline_secrets(value, field_path=child_path)
                    continue
                if _is_non_empty_secret_value(value):
                    raise ProjectRunConfigError(
                        f"Inline secret value is forbidden in run config field '{child_path}'.",
                        code=ERROR_RUN_CONFIG_INVALID,
                        suggested_action="use_credential_references_only",
                        details={"field": child_path},
                    )
                if isinstance(value, Mapping):
                    assert_no_inline_secrets(value, field_path=child_path)
                continue
            assert_no_inline_secrets(value, field_path=child_path)
    elif isinstance(payload, list):
        for index, item in enumerate(payload):
            assert_no_inline_secrets(item, field_path=f"{field_path}[{index}]")


def extract_credential_refs(
    base_config: Mapping[str, Any],
    *,
    api_keys_file: str = "",
) -> dict[str, Any]:
    """Extract credential **references only** from a translator config mapping.

    Never reads ``api_keys.json`` contents or environment variable values.
    """
    refs: dict[str, Any] = {}
    routing = base_config.get("model_routing")
    if isinstance(routing, Mapping):
        providers = routing.get("providers")
        if isinstance(providers, Mapping):
            for provider_id, entry in sorted(providers.items()):
                if not isinstance(entry, Mapping):
                    continue
                cred = entry.get("credential_ref")
                if isinstance(cred, Mapping):
                    refs[str(provider_id)] = copy.deepcopy(dict(cred))
    else:
        sync = base_config.get("sync") if isinstance(base_config.get("sync"), Mapping) else {}
        backend = str(sync.get("backend") or "gemini").strip().lower() or "gemini"
        if backend == "gemini":
            refs["sync:gemini"] = {"kind": "api_keys_json", "slot": "api_keys"}
        elif backend == "litellm":
            custom = sync.get("custom_litellm_providers")
            if isinstance(custom, list):
                for item in custom:
                    if not isinstance(item, Mapping):
                        continue
                    pid = str(item.get("id") or "").strip()
                    env_name = str(item.get("api_key_env") or "").strip()
                    if pid:
                        if env_name:
                            refs[f"sync:litellm:{pid}"] = {"kind": "env", "env_name": env_name}
                        elif not bool(item.get("requires_key", True)):
                            refs[f"sync:litellm:{pid}"] = {"kind": "none"}
            if not any(k.startswith("sync:litellm:") for k in refs):
                refs["sync:litellm"] = {"kind": "env", "env_name": ""}
        elif backend == "openai_compatible":
            refs["sync:openai_compatible"] = {"kind": "env", "env_name": ""}

        for section_name in ("sync", "batch"):
            section = base_config.get(section_name)
            if not isinstance(section, Mapping):
                continue
            rag = section.get("rag")
            if not isinstance(rag, Mapping):
                continue
            emb_env = str(rag.get("embedding_api_key_env") or "").strip()
            emb_backend = str(rag.get("embedding_backend") or "gemini").strip().lower()
            if emb_env:
                refs[f"{section_name}:embedding"] = {"kind": "env", "env_name": emb_env}
            elif emb_backend == "gemini":
                refs[f"{section_name}:embedding"] = {"kind": "api_keys_json", "slot": "api_keys"}

    resolved_keys_file = canonical_abs_path(api_keys_file) if api_keys_file else ""
    result = {
        "api_keys_file": resolved_keys_file,
        "provider_refs": refs,
    }
    assert_no_inline_secrets(result)
    return result


def _validate_tl_subdir(work_dir: Path, tl_subdir: str) -> tuple[str, Path]:
    import translator_runtime as runtime

    raw = str(tl_subdir or "").strip() or DEFAULT_TL_SUBDIR
    try:
        normalized = runtime.normalize_tl_subdir(raw)
        tl_dir = Path(canonical_abs_path(work_dir / normalized))
        runtime.ensure_tl_dir_within_base(str(work_dir), str(tl_dir), tl_subdir=normalized)
    except (runtime.InvalidTlSubdirError, ValueError) as exc:
        raise ProjectRunConfigError(
            f"Invalid tl_subdir '{raw}' for work_dir '{work_dir}': {exc}",
            code=ERROR_TARGET_INVALID,
            suggested_action="fix_tl_subdir",
            details={"tl_subdir": raw, "work_dir": str(work_dir)},
        ) from exc
    return normalized, tl_dir


def _has_renpy_markers_in_dir(game_dir: Path) -> bool:
    if not game_dir.is_dir():
        return False
    try:
        for path in game_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in _RENPY_SCRIPT_EXTENSIONS:
                return True
    except OSError:
        return False
    return False


def _has_tl_rpy_files(tl_dir: Path) -> bool:
    if not tl_dir.is_dir():
        return False
    try:
        return any(path.is_file() for path in tl_dir.rglob("*.rpy"))
    except OSError:
        return False


def _has_direct_html_files(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    try:
        return any(
            child.is_file() and child.suffix.lower() == ".html"
            for child in directory.iterdir()
        )
    except OSError:
        return False


def detect_and_validate_renpy_layout(
    candidate_root: Path | str,
    *,
    tl_subdir: str = DEFAULT_TL_SUBDIR,
    registry_entry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate that ``candidate_root`` is a Ren'Py project and return resolved layout paths.

    Refuses missing paths, non-directory paths, invalid ``tl_subdir``, RPG Maker
    MV/MZ, Unity, TyranoScript, SugarCube HTML projects, and directories without
    positive Ren'Py markers. Never falls back to any global project.
    """
    raw = str(candidate_root or "").strip()
    if not raw:
        raise ProjectRunConfigError(
            "Explicit project path is empty.",
            code=ERROR_TARGET_INVALID,
            suggested_action="pass_valid_project_root",
        )
    candidate = Path(canonical_abs_path(Path(raw).expanduser()))
    if not candidate.exists() or not candidate.is_dir():
        raise ProjectRunConfigError(
            f"Explicit project path does not exist or is not a directory: {candidate}",
            code=ERROR_TARGET_INVALID,
            suggested_action="pass_valid_project_root",
            details={"candidate_root": str(candidate)},
        )

    if registry_entry is not None:
        reg_engine = str(registry_entry.get("engine") or "renpy").strip().lower()
        in_pipeline = bool(registry_entry.get("in_renpy_pipeline", True))
        if reg_engine != "renpy" or not in_pipeline:
            raise ProjectRunConfigError(
                f"Registry project '{registry_entry.get('id', '')}' is not a Ren'Py pipeline project "
                f"(engine={reg_engine!r}, in_renpy_pipeline={in_pipeline!r}).",
                code=ERROR_ENGINE_MISMATCH,
                suggested_action="select_renpy_project",
                details={
                    "project_id": str(registry_entry.get("id") or ""),
                    "engine": reg_engine,
                    "in_renpy_pipeline": in_pipeline,
                },
            )

    material = detect_project_material(candidate)
    if material and material.get("engine") in {"rpgmaker_mv", "rpgmaker_mz"}:
        raise ProjectRunConfigError(
            f"Expected a Ren'Py project, but detected {material['engine']} at {material['content_root']}.",
            code=ERROR_ENGINE_MISMATCH,
            suggested_action="select_renpy_project",
            details={
                "candidate_root": str(candidate),
                "detected_engine": material["engine"],
                "content_root": material["content_root"],
            },
        )

    # Resolve project_root / work_dir / original_game_dir
    if candidate.name.lower() == "work":
        work_dir = candidate
        project_root = candidate.parent
    elif (candidate / "work").is_dir() and (
        (candidate / "work" / "game").is_dir()
        or (candidate / "original" / "game").is_dir()
        or (candidate / "work" / str(tl_subdir or DEFAULT_TL_SUBDIR).strip()).is_dir()
    ):
        project_root = candidate
        work_dir = candidate / "work"
    elif (candidate / "original" / "game").is_dir():
        project_root = candidate
        work_dir = candidate / "work"
    else:
        project_root = candidate
        work_dir = candidate

    project_root = Path(canonical_abs_path(project_root))
    work_dir = Path(canonical_abs_path(work_dir))
    work_exists = work_dir.is_dir()
    original_game_dir_path = project_root / "original" / "game"
    original_game_dir = (
        canonical_abs_path(original_game_dir_path) if original_game_dir_path.is_dir() else ""
    )

    # Check inferred engine on resolved project_root (catches unity/tyrano)
    inferred_engine, _ = games_registry.infer_engine(project_root)
    if inferred_engine in {"unity", "tyrano"}:
        raise ProjectRunConfigError(
            f"Expected a Ren'Py project, but detected {inferred_engine} at {project_root}.",
            code=ERROR_ENGINE_MISMATCH,
            suggested_action="select_renpy_project",
            details={"project_root": str(project_root), "detected_engine": inferred_engine},
        )

    # Also check project_root for RPG Maker material when candidate was nested work/
    if project_root != candidate:
        root_material = detect_project_material(project_root)
        if root_material and root_material.get("engine") in {"rpgmaker_mv", "rpgmaker_mz"}:
            raise ProjectRunConfigError(
                f"Expected a Ren'Py project, but detected {root_material['engine']} at {root_material['content_root']}.",
                code=ERROR_ENGINE_MISMATCH,
                suggested_action="select_renpy_project",
                details={
                    "project_root": str(project_root),
                    "detected_engine": root_material["engine"],
                },
            )

    normalized_tl_subdir, tl_dir = _validate_tl_subdir(work_dir, tl_subdir)

    has_renpy_work = _has_renpy_markers_in_dir(work_dir / "game")
    has_renpy_original = bool(original_game_dir) and _has_renpy_markers_in_dir(Path(original_game_dir))
    has_tl_files = _has_tl_rpy_files(tl_dir)
    if not (has_renpy_work or has_renpy_original or has_tl_files):
        if _has_direct_html_files(candidate) or _has_direct_html_files(project_root):
            raise ProjectRunConfigError(
                f"Expected a Ren'Py project, but found HTML files without Ren'Py markers at {project_root}.",
                code=ERROR_ENGINE_MISMATCH,
                suggested_action="select_renpy_project",
                details={"project_root": str(project_root), "detected_engine": "sugarcube"},
            )
        raise ProjectRunConfigError(
            f"No Ren'Py scripts, archives, or TL files found at {project_root}.",
            code=ERROR_ENGINE_MISMATCH,
            suggested_action="select_renpy_project",
            details={
                "project_root": str(project_root),
                "work_dir": str(work_dir),
                "tl_dir": str(tl_dir),
            },
        )

    return {
        "project_root": str(project_root),
        "work_dir": str(work_dir),
        "work_exists": bool(work_exists),
        "original_game_dir": original_game_dir,
        "tl_subdir": normalized_tl_subdir,
        "tl_dir": str(tl_dir),
        "tl_exists": tl_dir.is_dir(),
    }


def _hash_source_file(path: Path) -> str:
    """Hash source files deterministically without reading huge archives completely."""
    suffix = path.suffix.lower()
    if suffix in _FULL_HASH_EXTENSIONS:
        return atomic_io.file_sha256(path)
    stat = path.stat()
    size = stat.st_size
    hasher = hashlib.sha256()
    hasher.update(f"size:{size}:".encode("utf-8"))
    with path.open("rb") as handle:
        head = handle.read(_LARGE_FILE_EDGE_BYTES)
        hasher.update(head)
        if size > _LARGE_FILE_EDGE_BYTES:
            seek_pos = max(size - _LARGE_FILE_EDGE_BYTES, _LARGE_FILE_EDGE_BYTES)
            handle.seek(seek_pos)
            hasher.update(handle.read(_LARGE_FILE_EDGE_BYTES))
    return hasher.hexdigest()


def _matches_include_filters(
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


def compute_project_snapshot(
    layout: Mapping[str, Any],
    *,
    include_files: Sequence[str] | frozenset[str] = (),
    include_prefixes: Sequence[str] | frozenset[str] = (),
    fallback_version: str = "",
) -> dict[str, Any]:
    """Compute a deterministic snapshot digest for a validated Ren'Py layout."""
    project_root = Path(str(layout["project_root"]))
    work_dir = Path(str(layout["work_dir"]))
    tl_dir = Path(str(layout["tl_dir"]))
    original_game_dir = Path(str(layout["original_game_dir"])) if layout.get("original_game_dir") else None
    inc_files = frozenset(coerce_normalized_rel_path_set(list(include_files)))
    inc_prefixes = frozenset(coerce_normalized_rel_path_set(list(include_prefixes)))

    detected_version, version_source = games_registry.detect_game_version(project_root)
    version = detected_version or str(fallback_version or "").strip()
    if not detected_version and version:
        version_source = "registry"

    version_entries: list[list[str]] = []
    for parts in _VERSION_FILE_CANDIDATES:
        candidate = project_root.joinpath(*parts)
        if candidate.is_file():
            version_entries.append(["/".join(parts), atomic_io.file_sha256(candidate)])
    version_files_digest = _sha256_canonical(version_entries)

    tl_entries: list[list[str]] = []
    if tl_dir.is_dir():
        for path in sorted(
            (p for p in tl_dir.rglob("*.rpy") if p.is_file()),
            key=lambda item: item.relative_to(tl_dir).as_posix().lower(),
        ):
            rel = path.relative_to(tl_dir).as_posix()
            if not _matches_include_filters(rel, inc_files, inc_prefixes):
                continue
            tl_entries.append([rel, atomic_io.file_sha256(path)])
    tl_files_digest = _sha256_canonical(tl_entries)

    source_entries: list[list[str]] = []
    roots_to_scan: list[tuple[str, Path]] = []
    if original_game_dir is not None and original_game_dir.is_dir():
        roots_to_scan.append(("original/game", original_game_dir))
    work_game_dir = work_dir / "game"
    if work_game_dir.is_dir():
        roots_to_scan.append(("work/game", work_game_dir))
    for label, scan_root in roots_to_scan:
        if not scan_root.is_dir():
            continue
        for path in sorted(
            (
                p
                for p in scan_root.rglob("*")
                if p.is_file() and p.suffix.lower() in _RENPY_SCRIPT_EXTENSIONS
            ),
            key=lambda item: item.relative_to(scan_root).as_posix().lower(),
        ):
            rel = path.relative_to(scan_root).as_posix()
            # Exclude tl/ subtrees from the source inventory digest; they are covered by tl_files_digest.
            if rel.lower().startswith("tl/"):
                continue
            source_entries.append([f"{label}/{rel}", _hash_source_file(path)])
    source_inventory_digest = _sha256_canonical(source_entries)

    snapshot_core = {
        "work_exists": bool(work_dir.is_dir()),
        "tl_exists": bool(tl_dir.is_dir()),
        "version": version,
        "version_source": version_source,
        "version_files_digest": version_files_digest,
        "tl_file_count": len(tl_entries),
        "tl_files_digest": tl_files_digest,
        "source_file_count": len(source_entries),
        "source_inventory_digest": source_inventory_digest,
    }
    return {
        **snapshot_core,
        "digest": _sha256_canonical(snapshot_core),
    }


@dataclass(frozen=True)
class ProjectRunConfig:
    """Versioned, self-contained, secret-free binding for one isolated Ren'Py run."""

    schema_version: int
    kind: str
    created_at: str
    engine: str
    project: dict[str, Any]
    version: dict[str, Any]
    tl_scope: dict[str, Any]
    assets: dict[str, Any]
    isolation_paths: dict[str, Any]
    credentials: dict[str, Any]
    snapshot: dict[str, Any]
    effective_settings: dict[str, Any]
    config_fingerprint: str
    base_translator_config_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "created_at": self.created_at,
            "engine": self.engine,
            "project": copy.deepcopy(self.project),
            "version": copy.deepcopy(self.version),
            "tl_scope": copy.deepcopy(self.tl_scope),
            "assets": copy.deepcopy(self.assets),
            "isolation_paths": copy.deepcopy(self.isolation_paths),
            "credentials": copy.deepcopy(self.credentials),
            "snapshot": copy.deepcopy(self.snapshot),
            "effective_settings": copy.deepcopy(self.effective_settings),
            "config_fingerprint": self.config_fingerprint,
            "base_translator_config_path": self.base_translator_config_path,
        }
        assert_no_inline_secrets(payload)
        return payload

    def summary_metadata(self) -> dict[str, Any]:
        """Return a concise summary suitable for doctor/preflight output."""
        return {
            "project_id": str(self.project.get("id") or ""),
            "project_key": str(self.project.get("project_key") or ""),
            "project_root": str(self.project.get("project_root") or ""),
            "work_dir": str(self.project.get("work_dir") or ""),
            "tl_dir": str(self.tl_scope.get("tl_dir") or ""),
            "version": str(self.version.get("value") or ""),
            "log_dir": str(self.isolation_paths.get("log_dir") or ""),
            "sync_runs_dir": str(self.isolation_paths.get("sync_runs_dir") or ""),
            "rag_store_dir": str(self.isolation_paths.get("rag_store_dir") or ""),
            "source_index_store_dir": str(self.isolation_paths.get("source_index_store_dir") or ""),
            "glossary_file": str(self.assets.get("glossary_file") or ""),
            "config_fingerprint": self.config_fingerprint,
            "snapshot_digest": str(self.snapshot.get("digest") or ""),
            "credential_refs": copy.deepcopy(self.credentials),
        }


def _compute_config_fingerprint(
    *,
    schema_version: int,
    kind: str,
    engine: str,
    project: Mapping[str, Any],
    version: Mapping[str, Any],
    tl_scope: Mapping[str, Any],
    assets: Mapping[str, Any],
    isolation_paths: Mapping[str, Any],
    credentials: Mapping[str, Any],
    effective_settings: Mapping[str, Any],
) -> str:
    return _sha256_canonical(
        {
            "schema_version": schema_version,
            "kind": kind,
            "engine": engine,
            "project": project,
            "version": version,
            "tl_scope": tl_scope,
            "assets": assets,
            "isolation_paths": isolation_paths,
            "credentials": credentials,
            "effective_settings": effective_settings,
        }
    )


def _read_base_translator_config(base_config_path: Path | str | None) -> tuple[Path, dict[str, Any]]:
    path = Path(canonical_abs_path(base_config_path)) if base_config_path else _default_translator_config_path()
    if not path.is_file():
        return path, {}
    try:
        data = config_store.read_json_object(path, "translator_config")
    except ValueError as exc:
        raise ProjectRunConfigError(
            f"Failed to read base translator config '{path}': {exc}",
            code=ERROR_RUN_CONFIG_INVALID,
            suggested_action="fix_translator_config",
            details={"base_config_path": str(path)},
        ) from exc
    return path, data


def _resolve_registry_project(
    *,
    project_id: str,
    workspace: Path | str | None,
    base_config: Mapping[str, Any],
) -> tuple[Path, dict[str, Any]]:
    ws_raw = str(workspace or "").strip()
    if ws_raw:
        ws_path = Path(canonical_abs_path(Path(ws_raw).expanduser()))
    else:
        cfg_ws = str(base_config.get("workspace_root") or "").strip()
        if not cfg_ws:
            raise ProjectRunConfigError(
                "Workspace root is required to resolve --project-id; pass --workspace or configure workspace_root.",
                code=ERROR_TARGET_INVALID,
                suggested_action="pass_workspace_root",
                details={"project_id": project_id},
            )
        ws_path = Path(canonical_abs_path(Path(cfg_ws).expanduser()))

    registry_path = ws_path / games_registry.REGISTRY_FILENAME
    if not registry_path.is_file():
        raise ProjectRunConfigError(
            f"Games registry file not found: {registry_path}",
            code=ERROR_TARGET_INVALID,
            suggested_action="verify_workspace_and_registry",
            details={"workspace_root": str(ws_path), "registry_path": str(registry_path)},
        )
    try:
        registry = games_registry.load_registry(registry_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ProjectRunConfigError(
            f"Failed to load games registry '{registry_path}': {exc}",
            code=ERROR_TARGET_INVALID,
            suggested_action="verify_workspace_and_registry",
            details={"registry_path": str(registry_path)},
        ) from exc

    entry = games_registry.find_project(registry, project_id)
    if entry is None:
        raise ProjectRunConfigError(
            f"Project ID '{project_id}' was not found in {registry_path}.",
            code=ERROR_TARGET_INVALID,
            suggested_action="verify_project_id",
            details={"project_id": project_id, "registry_path": str(registry_path)},
        )
    rel_path = str(entry.get("path") or "").strip()
    if not rel_path:
        raise ProjectRunConfigError(
            f"Registry project '{project_id}' has an empty path.",
            code=ERROR_TARGET_INVALID,
            suggested_action="fix_registry_entry",
            details={"project_id": project_id},
        )
    candidate_root = ws_path / Path(rel_path.replace("\\", "/"))
    return candidate_root, dict(entry)


def _strip_global_project_bindings(
    base_config: Mapping[str, Any],
    *,
    work_dir: str,
    original_game_dir: str,
    tl_subdir: str,
    include_files: list[str],
    include_prefixes: list[str],
    isolation_paths: Mapping[str, Any],
) -> dict[str, Any]:
    """Build detached settings with all Project-A paths replaced or cleared."""
    settings = copy.deepcopy(dict(base_config))
    # Never inherit global project selection or engine overrides.
    settings["engine"] = "renpy"
    settings["game_root"] = work_dir
    settings["tl_subdir"] = tl_subdir
    settings["include_files"] = list(include_files)
    settings["include_prefixes"] = list(include_prefixes)

    glossary_file = os.path.join(work_dir, "glossary.json")
    macro_file = os.path.join(work_dir, "macro_setting.md")
    settings["glossary_file"] = glossary_file
    settings.pop("glossary_path", None)

    prepare = settings.get("prepare")
    prepare = dict(prepare) if isinstance(prepare, Mapping) else {}
    prepare["source_game_dir"] = original_game_dir if original_game_dir else ""
    settings["prepare"] = prepare

    # Re-home macro files and clear any foreign absolute store/graph dirs.
    for section_name in ("sync", "batch"):
        section = settings.get(section_name)
        section = dict(section) if isinstance(section, Mapping) else {}
        section["macro_setting_file"] = macro_file

        rag = section.get("rag")
        rag = dict(rag) if isinstance(rag, Mapping) else {}
        rag["store_dir"] = str(isolation_paths["rag_store_dir"])
        section["rag"] = rag

        source_index = section.get("source_index")
        source_index = dict(source_index) if isinstance(source_index, Mapping) else {}
        source_index["store_dir"] = str(isolation_paths["source_index_store_dir"])
        section["source_index"] = source_index

        story_memory = section.get("story_memory")
        story_memory = dict(story_memory) if isinstance(story_memory, Mapping) else {}
        story_memory["graph_file"] = str(isolation_paths["story_memory_graph_file"])
        section["story_memory"] = story_memory

        if section_name == "batch":
            pa = section.get("project_analysis")
            pa = dict(pa) if isinstance(pa, Mapping) else {}
            pa["store_dir"] = str(isolation_paths["project_analysis_store_dir"])
            section["project_analysis"] = pa
        settings[section_name] = section

    # Apply target project's own project_context_settings.json overrides.
    apply_project_context_settings_to_config(settings, work_dir)
    # Remove any inline secret fields if a legacy config ever carried them.
    _scrub_inline_secret_fields(settings)
    return settings


def _scrub_inline_secret_fields(payload: Any, *, field_path: str = "") -> None:
    if isinstance(payload, dict):
        for key in list(payload.keys()):
            key_lower = str(key).lower()
            child_path = f"{field_path}.{key}" if field_path else str(key)
            if key_lower in _SAFE_SECRET_METADATA_KEYS:
                continue
            if key_lower in _FORBIDDEN_SECRET_KEY_NAMES:
                if key_lower == "api_key" and field_path.endswith("rotation") and isinstance(payload[key], Mapping):
                    _scrub_inline_secret_fields(payload[key], field_path=child_path)
                    continue
                if _is_non_empty_secret_value(payload[key]):
                    payload.pop(key, None)
                    continue
            _scrub_inline_secret_fields(payload[key], field_path=child_path)
    elif isinstance(payload, list):
        for index, item in enumerate(payload):
            _scrub_inline_secret_fields(item, field_path=f"{field_path}[{index}]")


def resolve_project_run_config(
    *,
    project_id: str | None = None,
    workspace: Path | str | None = None,
    project_root: Path | str | None = None,
    tl_subdir: str | None = None,
    include_files: Sequence[str] | None = None,
    include_prefixes: Sequence[str] | None = None,
    isolation_root: Path | str | None = None,
    base_config_path: Path | str | None = None,
    api_keys_file: Path | str | None = None,
) -> ProjectRunConfig:
    """Resolve and bind one explicit Ren'Py target into an isolated :class:`ProjectRunConfig`.

    Precedence / conflict checks:
    - Exactly one of ``project_id`` or ``project_root`` must be provided.
    - ``workspace`` is only valid together with ``project_id``.
    - Global ``game_root`` and ``GAME_ROOT`` / ``SA_GAME_ROOT`` are ignored completely.
    """
    pid = str(project_id or "").strip()
    proot = str(project_root or "").strip()
    ws = str(workspace or "").strip()

    if pid and proot:
        raise ProjectRunConfigError(
            "Cannot combine --project-id with --project-root.",
            code=ERROR_TARGET_CONFLICT,
            suggested_action="choose_one_project_selector",
            semantic_exit_code=cli_contract.EXIT_USAGE,
        )
    if not pid and not proot:
        raise ProjectRunConfigError(
            "Specify either --project-id or --project-root.",
            code=ERROR_TARGET_CONFLICT,
            suggested_action="pass_project_id_or_root",
            semantic_exit_code=cli_contract.EXIT_USAGE,
        )
    if ws and not pid:
        raise ProjectRunConfigError(
            "--workspace requires --project-id.",
            code=ERROR_TARGET_CONFLICT,
            suggested_action="pass_project_id_with_workspace",
            semantic_exit_code=cli_contract.EXIT_USAGE,
        )

    resolved_base_cfg_path, base_config = _read_base_translator_config(base_config_path)

    registry_entry: dict[str, Any] | None = None
    if pid:
        candidate_root, registry_entry = _resolve_registry_project(
            project_id=pid,
            workspace=ws or None,
            base_config=base_config,
        )
    else:
        candidate_root = Path(proot)

    effective_tl_subdir = (
        str(tl_subdir).strip()
        if tl_subdir is not None and str(tl_subdir).strip()
        else (
            str(base_config.get("tl_subdir") or "").strip()
            or DEFAULT_TL_SUBDIR
        )
    )

    layout = detect_and_validate_renpy_layout(
        candidate_root,
        tl_subdir=effective_tl_subdir,
        registry_entry=registry_entry,
    )

    resolved_project_root = layout["project_root"]
    resolved_work_dir = layout["work_dir"]
    resolved_original_game_dir = layout["original_game_dir"]
    normalized_tl_subdir = layout["tl_subdir"]
    resolved_tl_dir = layout["tl_dir"]

    project_name = (
        str(registry_entry.get("name") or "").strip()
        if registry_entry is not None
        else Path(resolved_project_root).name
    )
    resolved_project_id = (
        str(registry_entry.get("id") or pid).strip()
        if registry_entry is not None
        else _slugify(Path(resolved_project_root).name)
    )
    project_key = canonical_project_key(resolved_project_root, project_name)

    iso_base = (
        Path(canonical_abs_path(isolation_root))
        if isolation_root is not None and str(isolation_root).strip()
        else _default_isolation_root()
    )
    log_dir = str(canonical_abs_path(iso_base / project_key))

    context_cfg = base_config.get("context_storage")
    context_cfg = context_cfg if isinstance(context_cfg, Mapping) else {}
    context_location = str(context_cfg.get("location") or "tool").strip().lower()
    if context_location not in {"tool", "game"}:
        context_location = "tool"
    game_dir_name = str(
        context_cfg.get("game_dir_name") or DEFAULT_CONTEXT_STORAGE_GAME_DIR_NAME
    ).strip() or DEFAULT_CONTEXT_STORAGE_GAME_DIR_NAME
    if context_location == "game":
        context_storage_root = canonical_abs_path(os.path.join(resolved_project_root, game_dir_name))
    else:
        context_storage_root = canonical_abs_path(os.path.join(log_dir, "context"))

    isolation_paths = {
        "isolation_root": str(iso_base),
        "log_dir": log_dir,
        "sync_runs_dir": canonical_abs_path(os.path.join(log_dir, "sync_runs")),
        "batch_jobs_dir": canonical_abs_path(os.path.join(log_dir, "batch_jobs")),
        "repair_runs_dir": canonical_abs_path(os.path.join(log_dir, "repair_runs")),
        "project_snapshots_dir": canonical_abs_path(os.path.join(log_dir, "project_snapshots")),
        "project_reconciliations_dir": canonical_abs_path(
            os.path.join(log_dir, "project_reconciliations")
        ),
        "project_translation_records_dir": canonical_abs_path(
            os.path.join(log_dir, "translation_records")
        ),
        "project_reuse_dir": canonical_abs_path(os.path.join(log_dir, "translation_reuse")),
        "review_index_dir": canonical_abs_path(os.path.join(log_dir, "review_index")),
        "context_storage_location": context_location,
        "context_storage_root": context_storage_root,
        "rag_store_dir": canonical_abs_path(os.path.join(context_storage_root, "rag_store")),
        "source_index_store_dir": canonical_abs_path(
            os.path.join(context_storage_root, "source_index_store")
        ),
        "project_analysis_store_dir": canonical_abs_path(
            os.path.join(context_storage_root, "project_analysis")
        ),
        "story_memory_graph_file": canonical_abs_path(
            os.path.join(context_storage_root, "story_memory", "story_graph.json")
        ),
        "usage_ledger_file": model_usage_ledger.usage_ledger_path(resolved_work_dir),
    }

    inc_files = sorted(coerce_normalized_rel_path_set(list(include_files or ())))
    inc_prefixes = sorted(coerce_normalized_rel_path_set(list(include_prefixes or ())))

    effective_settings = _strip_global_project_bindings(
        base_config,
        work_dir=resolved_work_dir,
        original_game_dir=resolved_original_game_dir,
        tl_subdir=normalized_tl_subdir,
        include_files=inc_files,
        include_prefixes=inc_prefixes,
        isolation_paths=isolation_paths,
    )

    fallback_version = (
        str(registry_entry.get("version") or "").strip() if registry_entry is not None else ""
    )
    snapshot = compute_project_snapshot(
        layout,
        include_files=inc_files,
        include_prefixes=inc_prefixes,
        fallback_version=fallback_version,
    )

    assets = {
        "glossary_file": effective_settings["glossary_file"],
        "sync_macro_setting_file": effective_settings["sync"]["macro_setting_file"],
        "batch_macro_setting_file": effective_settings["batch"]["macro_setting_file"],
        "source_game_dir": resolved_original_game_dir,
    }
    project = {
        "id": resolved_project_id,
        "name": project_name,
        "project_key": project_key,
        "project_root": resolved_project_root,
        "work_dir": resolved_work_dir,
        "original_game_dir": resolved_original_game_dir,
        "source": "registry" if registry_entry is not None else "explicit_path",
    }
    version = {
        "value": snapshot["version"],
        "source": snapshot["version_source"],
        "version_files_digest": snapshot["version_files_digest"],
    }
    tl_scope = {
        "tl_subdir": normalized_tl_subdir,
        "tl_dir": resolved_tl_dir,
        "include_files": inc_files,
        "include_prefixes": inc_prefixes,
    }

    keys_file = (
        str(api_keys_file)
        if api_keys_file is not None and str(api_keys_file).strip()
        else str(_default_api_keys_path())
    )
    credentials = extract_credential_refs(base_config, api_keys_file=keys_file)

    fingerprint = _compute_config_fingerprint(
        schema_version=SCHEMA_VERSION,
        kind=RUN_CONFIG_KIND,
        engine="renpy",
        project=project,
        version=version,
        tl_scope=tl_scope,
        assets=assets,
        isolation_paths=isolation_paths,
        credentials=credentials,
        effective_settings=effective_settings,
    )

    run_config = ProjectRunConfig(
        schema_version=SCHEMA_VERSION,
        kind=RUN_CONFIG_KIND,
        created_at=_utc_now_iso(),
        engine="renpy",
        project=project,
        version=version,
        tl_scope=tl_scope,
        assets=assets,
        isolation_paths=isolation_paths,
        credentials=credentials,
        snapshot=snapshot,
        effective_settings=effective_settings,
        config_fingerprint=fingerprint,
        base_translator_config_path=str(resolved_base_cfg_path),
    )
    assert_no_inline_secrets(run_config.to_dict())
    return run_config


def write_project_run_config(run_config: ProjectRunConfig, path: Path | str) -> Path:
    """Persist ``run_config`` atomically after asserting no inline secrets exist."""
    target = Path(canonical_abs_path(path))
    payload = run_config.to_dict()
    assert_no_inline_secrets(payload)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_io.atomic_write_json(str(target), payload, ensure_ascii=False, indent=2)
    return target


def load_project_run_config(path: Path | str) -> ProjectRunConfig:
    """Load and cryptographically verify a frozen :class:`ProjectRunConfig` file."""
    target = Path(canonical_abs_path(path))
    if not target.is_file():
        raise ProjectRunConfigError(
            f"Run config file not found: {target}",
            code=ERROR_RUN_CONFIG_INVALID,
            suggested_action="pass_valid_run_config",
            details={"run_config_path": str(target)},
        )
    try:
        raw = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError, UnicodeError) as exc:
        raise ProjectRunConfigError(
            f"Failed to parse run config '{target}': {exc}",
            code=ERROR_RUN_CONFIG_INVALID,
            suggested_action="regenerate_run_config",
            details={"run_config_path": str(target)},
        ) from exc
    if not isinstance(raw, dict):
        raise ProjectRunConfigError(
            f"Run config must be a JSON object: {target}",
            code=ERROR_RUN_CONFIG_INVALID,
            suggested_action="regenerate_run_config",
            details={"run_config_path": str(target)},
        )
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ProjectRunConfigError(
            f"Unsupported run config schema_version: {raw.get('schema_version')!r}",
            code=ERROR_RUN_CONFIG_INVALID,
            suggested_action="regenerate_run_config",
            details={"schema_version": raw.get("schema_version")},
        )
    if raw.get("kind") != RUN_CONFIG_KIND:
        raise ProjectRunConfigError(
            f"Unsupported run config kind: {raw.get('kind')!r}",
            code=ERROR_RUN_CONFIG_INVALID,
            suggested_action="regenerate_run_config",
            details={"kind": raw.get("kind")},
        )
    if raw.get("engine") != "renpy":
        raise ProjectRunConfigError(
            f"Isolated run config only supports engine='renpy', got {raw.get('engine')!r}.",
            code=ERROR_ENGINE_MISMATCH,
            suggested_action="select_renpy_project",
            details={"engine": raw.get("engine")},
        )
    assert_no_inline_secrets(raw)

    required_dicts = (
        "project",
        "version",
        "tl_scope",
        "assets",
        "isolation_paths",
        "credentials",
        "snapshot",
        "effective_settings",
    )
    for field_name in required_dicts:
        if not isinstance(raw.get(field_name), dict):
            raise ProjectRunConfigError(
                f"Run config field '{field_name}' must be an object.",
                code=ERROR_RUN_CONFIG_INVALID,
                suggested_action="regenerate_run_config",
                details={"field": field_name},
            )

    stored_fp = str(raw.get("config_fingerprint") or "")
    expected_fp = _compute_config_fingerprint(
        schema_version=raw["schema_version"],
        kind=raw["kind"],
        engine=raw["engine"],
        project=raw["project"],
        version=raw["version"],
        tl_scope=raw["tl_scope"],
        assets=raw["assets"],
        isolation_paths=raw["isolation_paths"],
        credentials=raw["credentials"],
        effective_settings=raw["effective_settings"],
    )
    if not stored_fp or stored_fp != expected_fp:
        raise ProjectRunConfigError(
            "Run config fingerprint mismatch; the config appears tampered or corrupted.",
            code=ERROR_RUN_CONFIG_INVALID,
            suggested_action="regenerate_run_config",
            details={"expected_fingerprint": expected_fp, "stored_fingerprint": stored_fp},
        )

    return ProjectRunConfig(
        schema_version=raw["schema_version"],
        kind=raw["kind"],
        created_at=str(raw.get("created_at") or ""),
        engine=raw["engine"],
        project=raw["project"],
        version=raw["version"],
        tl_scope=raw["tl_scope"],
        assets=raw["assets"],
        isolation_paths=raw["isolation_paths"],
        credentials=raw["credentials"],
        snapshot=raw["snapshot"],
        effective_settings=raw["effective_settings"],
        config_fingerprint=stored_fp,
        base_translator_config_path=str(raw.get("base_translator_config_path") or ""),
    )


def verify_project_run_config(run_config: ProjectRunConfig) -> dict[str, Any]:
    """Re-validate layout and snapshot digest on disk for ``run_config``.

    Raises :class:`ProjectRunConfigError` with ``PROJECT_SNAPSHOT_CHANGED`` if
    any bound snapshot field drifted since the config was created.
    """
    project_root = str(run_config.project.get("project_root") or "")
    tl_subdir = str(run_config.tl_scope.get("tl_subdir") or DEFAULT_TL_SUBDIR)
    layout = detect_and_validate_renpy_layout(project_root, tl_subdir=tl_subdir)
    live_snapshot = compute_project_snapshot(
        layout,
        include_files=run_config.tl_scope.get("include_files") or (),
        include_prefixes=run_config.tl_scope.get("include_prefixes") or (),
        fallback_version=str(run_config.version.get("value") or "")
        if run_config.version.get("source") == "registry"
        else "",
    )
    expected_digest = str(run_config.snapshot.get("digest") or "")
    actual_digest = str(live_snapshot.get("digest") or "")
    if actual_digest != expected_digest:
        changed_fields = sorted(
            key
            for key in set(run_config.snapshot.keys()) | set(live_snapshot.keys())
            if key != "digest" and run_config.snapshot.get(key) != live_snapshot.get(key)
        )
        raise ProjectRunConfigError(
            "Project snapshot changed since the run config was bound; refusing to run.",
            code=ERROR_SNAPSHOT_CHANGED,
            suggested_action="regenerate_run_config",
            details={
                "project_root": project_root,
                "changed_fields": changed_fields,
                "expected_digest": expected_digest,
                "actual_digest": actual_digest,
            },
        )
    return live_snapshot


def refresh_project_run_config_snapshot(
    run_config: ProjectRunConfig,
) -> tuple[ProjectRunConfig, bool]:
    """Recompute the on-disk snapshot for *run_config* without reading global config.

    Returns ``(updated_config, changed)``. If the snapshot digest is unchanged,
    the original *run_config* instance is returned with ``changed=False``.
    """
    project_root = str(run_config.project.get("project_root") or "")
    tl_subdir = str(run_config.tl_scope.get("tl_subdir") or DEFAULT_TL_SUBDIR)
    layout = detect_and_validate_renpy_layout(project_root, tl_subdir=tl_subdir)
    live_snapshot = compute_project_snapshot(
        layout,
        include_files=run_config.tl_scope.get("include_files") or (),
        include_prefixes=run_config.tl_scope.get("include_prefixes") or (),
        fallback_version=str(run_config.version.get("value") or "")
        if run_config.version.get("source") == "registry"
        else "",
    )
    if str(live_snapshot.get("digest") or "") == str(run_config.snapshot.get("digest") or ""):
        return run_config, False

    new_version = copy.deepcopy(run_config.version)
    if live_snapshot.get("version_files_digest") != run_config.version.get("version_files_digest"):
        new_version = {
            "value": live_snapshot["version"],
            "source": live_snapshot["version_source"],
            "version_files_digest": live_snapshot["version_files_digest"],
        }
    new_project = copy.deepcopy(run_config.project)
    new_project["work_dir"] = layout["work_dir"]
    new_project["original_game_dir"] = layout["original_game_dir"]
    new_tl_scope = copy.deepcopy(run_config.tl_scope)
    new_tl_scope["tl_dir"] = layout["tl_dir"]
    new_assets = copy.deepcopy(run_config.assets)
    new_assets["source_game_dir"] = layout["original_game_dir"]

    fingerprint = _compute_config_fingerprint(
        schema_version=run_config.schema_version,
        kind=run_config.kind,
        engine=run_config.engine,
        project=new_project,
        version=new_version,
        tl_scope=new_tl_scope,
        assets=new_assets,
        isolation_paths=run_config.isolation_paths,
        credentials=run_config.credentials,
        effective_settings=run_config.effective_settings,
    )
    updated = ProjectRunConfig(
        schema_version=run_config.schema_version,
        kind=run_config.kind,
        created_at=_utc_now_iso(),
        engine=run_config.engine,
        project=new_project,
        version=new_version,
        tl_scope=new_tl_scope,
        assets=new_assets,
        isolation_paths=copy.deepcopy(run_config.isolation_paths),
        credentials=copy.deepcopy(run_config.credentials),
        snapshot=live_snapshot,
        effective_settings=copy.deepcopy(run_config.effective_settings),
        config_fingerprint=fingerprint,
        base_translator_config_path=run_config.base_translator_config_path,
    )
    assert_no_inline_secrets(updated.to_dict())
    return updated, True


def materialize_isolated_translator_config(run_config: ProjectRunConfig) -> dict[str, Any]:
    """Produce a detached, secret-free ``translator_config`` dict scoped strictly to ``run_config``."""
    cfg = copy.deepcopy(run_config.effective_settings)
    work_dir = str(run_config.project["work_dir"])
    cfg["engine"] = "renpy"
    cfg["game_root"] = work_dir
    cfg["tl_subdir"] = str(run_config.tl_scope["tl_subdir"])
    cfg["include_files"] = list(run_config.tl_scope.get("include_files") or ())
    cfg["include_prefixes"] = list(run_config.tl_scope.get("include_prefixes") or ())
    cfg["glossary_file"] = str(run_config.assets["glossary_file"])
    cfg.pop("glossary_path", None)

    prepare = cfg.get("prepare")
    prepare = dict(prepare) if isinstance(prepare, Mapping) else {}
    prepare["source_game_dir"] = str(run_config.assets.get("source_game_dir") or "")
    cfg["prepare"] = prepare

    for section_name, macro_key in (
        ("sync", "sync_macro_setting_file"),
        ("batch", "batch_macro_setting_file"),
    ):
        section = cfg.get(section_name)
        section = dict(section) if isinstance(section, Mapping) else {}
        section["macro_setting_file"] = str(run_config.assets[macro_key])

        rag = section.get("rag")
        rag = dict(rag) if isinstance(rag, Mapping) else {}
        rag["store_dir"] = str(run_config.isolation_paths["rag_store_dir"])
        section["rag"] = rag

        source_index = section.get("source_index")
        source_index = dict(source_index) if isinstance(source_index, Mapping) else {}
        source_index["store_dir"] = str(run_config.isolation_paths["source_index_store_dir"])
        section["source_index"] = source_index

        story_memory = section.get("story_memory")
        story_memory = dict(story_memory) if isinstance(story_memory, Mapping) else {}
        story_memory["graph_file"] = str(run_config.isolation_paths["story_memory_graph_file"])
        section["story_memory"] = story_memory

        if section_name == "batch":
            pa = section.get("project_analysis")
            pa = dict(pa) if isinstance(pa, Mapping) else {}
            pa["store_dir"] = str(run_config.isolation_paths["project_analysis_store_dir"])
            section["project_analysis"] = pa
        cfg[section_name] = section

    assert_no_inline_secrets(cfg)
    return cfg


def validate_isolated_command(command: str) -> None:
    """Enforce the isolated Ren'Py command allowlist and non-writeback policy."""
    cmd = str(command or "").strip()
    if cmd in FORBIDDEN_WRITEBACK_COMMANDS:
        raise ProjectRunConfigError(
            f"Writeback command '{cmd}' is forbidden in isolated project execution (#716).",
            code=ERROR_WRITEBACK_FORBIDDEN,
            suggested_action="use_check_only_workflow",
            details={"command": cmd},
        )
    if cmd not in ISOLATED_RENPY_ALLOWED_COMMANDS:
        raise ProjectRunConfigError(
            f"Command '{cmd}' is not allowed with explicit isolated project targets.",
            code=ERROR_TARGET_NOT_SUPPORTED,
            suggested_action="choose_supported_isolated_command",
            details={"command": cmd},
        )


@dataclass(frozen=True)
class IsolatedCommandResult:
    """Result captured from one isolated child-subprocess CLI invocation."""

    command: str
    argv: tuple[str, ...]
    run_config_path: str
    returncode: int
    stdout: str
    stderr: str
    envelope: dict[str, Any] | None


def run_isolated_renpy_command(
    run_config: ProjectRunConfig,
    command: str,
    command_args: Sequence[str] = (),
    *,
    run_config_path: Path | str | None = None,
    python_exe: str | None = None,
    script_path: Path | str | None = None,
    timeout: float | None = None,
    env_overrides: Mapping[str, str] | None = None,
) -> IsolatedCommandResult:
    """Execute one isolated Ren'Py CLI command in a fresh child subprocess.

    Strips ``GAME_ROOT`` and ``SA_GAME_ROOT`` from the child environment, never
    passes credentials via command arguments, and refuses writeback commands.
    """
    validate_isolated_command(command)
    verify_project_run_config(run_config)

    if run_config_path is not None and str(run_config_path).strip():
        cfg_path = write_project_run_config(run_config, run_config_path)
    else:
        run_cfg_dir = Path(str(run_config.isolation_paths["log_dir"])) / "run_configs"
        cfg_path = write_project_run_config(run_config, run_cfg_dir / f"{uuid.uuid4().hex}.json")

    exe = python_exe or sys.executable
    batch_script = (
        Path(canonical_abs_path(script_path))
        if script_path is not None
        else _tool_root() / "gemini_translate_batch.py"
    )
    argv = (str(exe), str(batch_script), str(command), *tuple(str(a) for a in command_args), "--run-config", str(cfg_path))

    child_env = dict(os.environ)
    child_env.pop("GAME_ROOT", None)
    child_env.pop("SA_GAME_ROOT", None)
    child_env["PYTHONIOENCODING"] = "utf-8"
    child_env["PYTHONUTF8"] = "1"
    if env_overrides:
        for key, value in env_overrides.items():
            if value is None:
                child_env.pop(str(key), None)
            else:
                child_env[str(key)] = str(value)

    completed = subprocess.run(
        list(argv),
        cwd=str(_tool_root()),
        env=child_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )

    envelope: dict[str, Any] | None = None
    stdout_text = completed.stdout or ""
    if stdout_text.strip():
        try:
            envelope = cli_contract.parse_result_envelope(stdout_text)
        except ValueError:
            envelope = None

    return IsolatedCommandResult(
        command=str(command),
        argv=argv,
        run_config_path=str(cfg_path),
        returncode=int(completed.returncode),
        stdout=stdout_text,
        stderr=completed.stderr or "",
        envelope=envelope,
    )
