"""Explicit product engine selection and audited MV material configuration.

Missing engine detects MV materials, otherwise preserving Ren'Py behavior. MV's game_root is a controlled
content copy; source_root and the independently approved hash window are
resolved relative to the configuration file, never inferred from that copy.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import json
from pathlib import Path
from typing import Any, Mapping

from .rpgmaker_mv import MvSupportWindow
from .rpgmaker_mv_fields import parse_display_fields


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f'Non-finite JSON value: {value}')


def _load_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'),
                      object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def read_project_configuration(config_file: str | Path) -> dict:
    """Read product configuration without interpreting malformed JSON as Ren'Py."""
    path = Path(config_file)
    if not path.exists():
        return {}
    try:
        value = _load_json(path)
        if not isinstance(value, dict):
            raise ValueError('Project configuration must be a JSON object.')
        return resolve_project_configuration(value, path)
    except (OSError, ValueError, UnicodeError, RecursionError) as exc:
        if isinstance(exc, ValueError) and str(exc) == 'Project configuration must be a JSON object.':
            raise
        raise ValueError(f'Project configuration is unreadable: {exc}') from exc


def detect_project_material(game_root: Any, config_file: str | Path | None = None) -> dict | None:
    """Recognize bounded on-disk engine markers, without approving compatibility.

    Inspect the selected root, its packaged ``www`` and a conventional
    original/work layout, including Ren'Py's original/game + work/game. No
    artifact tree, sibling project, translation scope or support window is selected.
    """
    if not isinstance(game_root, (str, Path)) or not str(game_root).strip():
        return None
    root = Path(game_root).expanduser()
    if not root.is_absolute() and config_file is not None:
        root = Path(config_file).resolve().parent / root
    candidates = [root, root / 'www']
    if (root / 'original').is_dir() and (root / 'work').is_dir():
        candidates.extend((root / 'work', root / 'work' / 'www'))
    for content in candidates:
        if not (content / 'data').is_dir():
            continue
        for engine, core in (('rpgmaker_mz', 'rmmz_core.js'), ('rpgmaker_mv', 'rpg_core.js')):
            if (content / 'js' / core).is_file():
                return {'engine': engine, 'content_root': str(content.resolve())}
    renpy_root = root
    games = [root / 'game']
    if (root / 'original' / 'game').is_dir() and (root / 'work').is_dir():
        renpy_root = root / 'work'
        games = [renpy_root / 'game', root / 'original' / 'game', *games]
    for game in games:
        if game.is_dir() and any(any(game.glob(pattern)) for pattern in ('*.rpy', '*.rpyc', '*.rpa')):
            return {'engine': 'renpy', 'content_root': str(renpy_root.resolve())}
    return None


def mv_project_asset_roots(content_root: str | Path) -> tuple[Path, ...]:
    """Bound assets to the content copy and its recognized MV package/project.

    Root correction preserves assets in the former package or original/work
    project root. Admit at most two ancestors, and only when bounded material
    detection resolves each ancestor back to this exact target content root.
    Callers must still enforce canonical containment for the actual asset.
    """
    content = Path(content_root).resolve()
    roots = [content]
    for parent in tuple(content.parents)[:2]:
        material = detect_project_material(parent)
        if (material and material['engine'] == 'rpgmaker_mv'
                and Path(material['content_root']) == content):
            roots.append(parent)
    return tuple(roots)


SUPPORTED_ENGINES = ("renpy", "rpgmaker_mv", "sugarcube")


def project_engine(config: Mapping[str, Any], *, config_file: str | Path | None = None) -> str:
    """Honor explicit engines; infer MV when an older config omits the field."""
    if 'engine' not in config:
        material = detect_project_material(config.get('game_root'), config_file)
        if material and material['engine'] == 'rpgmaker_mv':
            return 'rpgmaker_mv'
    value = config.get('engine', 'renpy')
    if value not in SUPPORTED_ENGINES:
        raise ValueError("engine must be renpy, rpgmaker_mv or sugarcube.")
    return str(value)


def resolve_project_configuration(config: Mapping[str, Any], config_file: str | Path) -> dict:
    """Resolve MV engine/content roots in memory, preserving every scope field.

    Readers, including doctor, never persist this projection. Explicit Ren'Py
    selections are kept for mismatch diagnostics; choosing a directory in the
    GUI is a separate saved project-selection action.
    """
    result = copy.deepcopy(dict(config))
    if project_engine(config, config_file=config_file) == 'rpgmaker_mv':
        material = detect_project_material(config.get('game_root'), config_file)
        result['engine'] = 'rpgmaker_mv'
        if material and material['engine'] == 'rpgmaker_mv':
            original = Path(config['game_root']).expanduser()
            if not original.is_absolute():
                original = Path(config_file).resolve().parent / original
            if str(original.resolve()) != material['content_root']:
                from foundation.project_asset_paths import normalize_relative_project_assets_in_config
                normalize_relative_project_assets_in_config(result, str(original.resolve()))
            result['game_root'] = material['content_root']
    return result


def detect_project_engine_mismatch(
    config: Mapping[str, Any],
    config_file: str | Path,
    *,
    game_root: str | Path | None = None,
) -> dict | None:
    """Report RPG Maker markers under a Ren'Py selection, without approving MV.

    Inspect only the selected directory and its packaged ``www`` content root.
    A data directory plus a core file is diagnostic evidence, never an engine
    selection, support window, source-copy inference or configuration write.
    """
    if project_engine(config, config_file=config_file) != 'renpy':
        return None
    value = game_root if game_root is not None else config.get('game_root')
    material = detect_project_material(value, config_file)
    if not material or material['engine'] == 'renpy':
        return None
    detected, content_root = material['engine'], material['content_root']
    action = (
        'Choose the detected MV engine and configure its independent source and audited support window.'
        if detected == 'rpgmaker_mv' else 'RPG Maker MZ is unsupported; select a supported project.'
    )
    return {
        'code': 'engine.project_mismatch', 'severity': 'error',
        'message': f'Configured engine is renpy, but {detected} material was found at {content_root}. {action}',
        'suggested_action': 'configure_project_engine',
        'details': {'configured_engine': 'renpy', 'detected_engine': detected,
                    'content_root': content_root},
    }


class ProjectEngineMismatchError(ValueError):
    """Expose the same engine-selection diagnostic to CLI and GUI consumers."""

    def __init__(self, issue: dict):
        self.issue = issue
        super().__init__(issue['message'])


class MvProjectSetupRequiredError(ValueError):
    """A project execution must wait for explicit MV material configuration."""


DEFAULT_SUGARCUBE_REQUEST_GROUPING = "file_order"
DEFAULT_SUGARCUBE_GLOSSARY_INPUT_BUDGET = 512
DEFAULT_SUGARCUBE_MACRO_SETTING_INPUT_BUDGET = 512
DEFAULT_SUGARCUBE_BATCH_MAX_REQUESTS = 600
DEFAULT_SUGARCUBE_BATCH_MAX_ENQUEUED_TOKENS = 10_000_000
SUGARCUBE_REQUEST_GROUPINGS = (DEFAULT_SUGARCUBE_REQUEST_GROUPING, "scene")
SUGARCUBE_RUN_BUDGET_MAX = 2**31 - 1  # QSpinBox's largest representable value.


@dataclass(frozen=True)
class SugarCubeProjectConfig:
    root: Path
    source_html: Path
    output_html: Path
    candidate_ids: tuple[str, ...]
    request_grouping: str = DEFAULT_SUGARCUBE_REQUEST_GROUPING
    max_total_attempts_per_run: int | None = None
    max_elapsed_seconds: int | None = None
    max_in_flight: int | None = None
    glossary_input_budget: int = DEFAULT_SUGARCUBE_GLOSSARY_INPUT_BUDGET
    macro_setting_input_budget: int = DEFAULT_SUGARCUBE_MACRO_SETTING_INPUT_BUDGET
    batch_max_requests: int = DEFAULT_SUGARCUBE_BATCH_MAX_REQUESTS
    batch_max_enqueued_tokens: int = DEFAULT_SUGARCUBE_BATCH_MAX_ENQUEUED_TOKENS
    confirmed_wiki_literals_file: Path | None = None
    localize_builtin_ui: bool = False
    codex_index_passages: tuple[str, ...] = ()
    codex_entry_passages: tuple[str, ...] = ()


def read_sugarcube_project_config(
    config: Mapping[str, Any], config_file: str | Path,
) -> SugarCubeProjectConfig:
    """Resolve project-local source, output and confirmation paths and execution settings."""
    if project_engine(config, config_file=config_file) != "sugarcube":
        raise ValueError("SugarCube configuration requires engine=sugarcube.")
    root = _path(config.get("game_root"), Path(config_file).resolve().parent, "game_root")
    section = config.get("sugarcube")
    if not isinstance(section, Mapping):
        raise ValueError("sugarcube must be an object.")
    source = _path(section.get("source_html"), root, "sugarcube.source_html")
    output = _path(section.get("output_html"), root, "sugarcube.output_html")
    if any(path.suffix.lower() != ".html" or not path.is_relative_to(root)
           for path in (source, output)):
        raise ValueError("SugarCube source and output must be .html files within game_root.")
    if source == output or (output.exists() and source.is_file() and source.samefile(output)):
        raise ValueError("SugarCube output must be independent of the source HTML.")
    raw_output = Path(str(section["output_html"]).strip()).expanduser()
    raw_output = raw_output if raw_output.is_absolute() else root / raw_output
    if raw_output.is_symlink():
        raise ValueError("SugarCube output must not be a symbolic link.")
    # Run artifacts contain HTML previews and must stay separate from the release target.
    if output.is_relative_to((root / "logs").resolve()):
        raise ValueError("SugarCube output must stay outside the project logs.")
    confirmation_key = "confirmed_wiki_literals_file"
    confirmation_value = section.get(confirmation_key, "")
    if not isinstance(confirmation_value, str):
        raise ValueError(f"sugarcube.{confirmation_key} must be a path string.")
    confirmation = _path(confirmation_value, root, f"sugarcube.{confirmation_key}") if confirmation_value.strip() else None
    if confirmation is not None and (confirmation.suffix.lower() != ".json" or not confirmation.is_relative_to(root)):
        raise ValueError(f"sugarcube.{confirmation_key} must be a .json file within game_root.")
    if confirmation is not None:
        from .coverage import default_coverage_review_path

        if confirmation == Path(default_coverage_review_path(root)).resolve():
            raise ValueError(f"sugarcube.{confirmation_key} must be separate from coverage_review.json.")
    ids = section.get("candidate_ids", [])
    if (not isinstance(ids, list) or any(not isinstance(item, str) or not item.strip() for item in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("sugarcube.candidate_ids must be a list of unique nonempty IDs.")
    codex_scopes: dict[str, tuple[str, ...]] = {}
    for name in ("codex_index_passages", "codex_entry_passages"):
        raw_scope = section.get(name, [])
        if not isinstance(raw_scope, list) or any(not isinstance(item, str) or not item.strip() for item in raw_scope):
            raise ValueError(f"sugarcube.{name} must be a list of unique nonempty passage IDs or names.")
        normalized_scope = tuple(item.strip() for item in raw_scope)
        if len(set(normalized_scope)) != len(normalized_scope):
            raise ValueError(f"sugarcube.{name} must be a list of unique nonempty passage IDs or names.")
        codex_scopes[name] = normalized_scope
    grouping = section.get("request_grouping", DEFAULT_SUGARCUBE_REQUEST_GROUPING)
    if not isinstance(grouping, str) or grouping not in SUGARCUBE_REQUEST_GROUPINGS:
        raise ValueError("sugarcube.request_grouping must be file_order or scene.")
    budget = {}
    for name in ("max_total_attempts_per_run", "max_elapsed_seconds", "max_in_flight"):
        if name in section:
            value = section[name]
            if type(value) is not int or not 1 <= value <= SUGARCUBE_RUN_BUDGET_MAX:
                raise ValueError(f"sugarcube.{name} must be an integer from 1 to {SUGARCUBE_RUN_BUDGET_MAX}.")
            budget[name] = value
    for name, default in (
        ("glossary_input_budget", DEFAULT_SUGARCUBE_GLOSSARY_INPUT_BUDGET),
        ("macro_setting_input_budget", DEFAULT_SUGARCUBE_MACRO_SETTING_INPUT_BUDGET),
    ):
        value = section.get(name, default)
        if type(value) is not int or not 0 <= value <= SUGARCUBE_RUN_BUDGET_MAX:
            raise ValueError(f"sugarcube.{name} must be an integer from 0 to {SUGARCUBE_RUN_BUDGET_MAX}.")
        budget[name] = value
    for name, default in (
        ("batch_max_requests", DEFAULT_SUGARCUBE_BATCH_MAX_REQUESTS),
        ("batch_max_enqueued_tokens", DEFAULT_SUGARCUBE_BATCH_MAX_ENQUEUED_TOKENS),
    ):
        value = section.get(name, default)
        if type(value) is not int or not 1 <= value <= SUGARCUBE_RUN_BUDGET_MAX:
            raise ValueError(f"sugarcube.{name} must be an integer from 1 to {SUGARCUBE_RUN_BUDGET_MAX}.")
        budget[name] = value
    localize_builtin_ui = section.get("localize_builtin_ui", False)
    if type(localize_builtin_ui) is not bool:
        raise ValueError("sugarcube.localize_builtin_ui must be a boolean.")
    return SugarCubeProjectConfig(root, source, output, tuple(ids), grouping,
                                  confirmed_wiki_literals_file=confirmation,
                                  localize_builtin_ui=localize_builtin_ui, **codex_scopes, **budget)


def _path(value: Any, base: Path, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be an explicit nonempty path.")
    path = Path(value.strip()).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


DEFAULT_MV_MAX_IN_FLIGHT = 1
MAX_MV_MAX_IN_FLIGHT = 32


@dataclass(frozen=True)
class MvProjectConfig:
    """Resolved material paths and the strict opt-in display field selection."""
    source_root: Path
    target_root: Path
    window_file: Path
    window: MvSupportWindow
    occurrence_scope_file: Path | None = None
    context_metadata_file: Path | None = None
    display_fields: tuple[str, ...] = ()
    reviewed_history_file: Path | None = None
    reuse_duplicate_events: bool = False
    max_in_flight: int = DEFAULT_MV_MAX_IN_FLIGHT
    max_total_attempts_per_run: int | None = None
    max_elapsed_seconds: int | None = None


def load_approved_support_window(window_file: str | Path) -> MvSupportWindow:
    """Read an explicitly approved schema-1 MV support window file.

    Rejects compatibility investigation reports and pending-review drafts so
    generated investigation artifacts can never be treated as approvals.
    """
    path = Path(window_file)
    try:
        payload = _load_json(path)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError(f"MV support window cannot be read: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(
            "Invalid MV support window schema; expected version 1, material_sha256 and boolean message_styles."
        )
    if (
        payload.get("kind") in {"mv_support_window_draft", "mv_compatibility_report"}
        or "draft_schema_version" in payload
        or "report_schema_version" in payload
        or "candidate_support_window" in payload
        or payload.get("approved") is False
        or payload.get("may_be_used_as_support_window") is False
        or (
            isinstance(payload.get("approval_status"), str)
            and payload.get("approval_status") != "approved"
        )
    ):
        raise ValueError(
            "MV compatibility draft or report cannot be used directly as an approved "
            "support_window_file; complete independent review and create an explicit "
            "approved schema-1 support window file."
        )
    if (
        type(payload.get("schema_version")) is not int
        or payload["schema_version"] != 1
        or not isinstance(payload.get("material_sha256"), dict)
        or type(payload.get("message_styles", False)) is not bool
    ):
        raise ValueError(
            "Invalid MV support window schema; expected version 1, material_sha256 and boolean message_styles."
        )
    return MvSupportWindow(
        payload["material_sha256"],
        message_styles=payload.get("message_styles", False),
    )


def read_mv_project_config(config: Mapping[str, Any], config_file: str | Path) -> MvProjectConfig:
    """Resolve a schema-1 window and strict display opt-ins without approving bytes."""
    config = resolve_project_configuration(config, config_file)
    if project_engine(config) != "rpgmaker_mv":
        raise ValueError("MV configuration requires engine=rpgmaker_mv.")
    section = config.get("rpgmaker_mv")
    if not isinstance(section, Mapping):
        raise ValueError("rpgmaker_mv must be an object.")
    base = Path(config_file).resolve().parent
    source = _path(section.get("source_root"), base, "rpgmaker_mv.source_root")
    source_material = detect_project_material(source)
    if source_material and source_material['engine'] == 'rpgmaker_mv':
        source = Path(source_material['content_root'])
    target = _path(config.get("game_root"), base, "game_root")
    window_file = _path(section.get("support_window_file"), base, "rpgmaker_mv.support_window_file")
    reuse = section.get('reuse_duplicate_events', False)
    if not isinstance(reuse, bool):
        raise ValueError('rpgmaker_mv.reuse_duplicate_events must be a boolean.')
    raw_max_in_flight = section.get('max_in_flight', DEFAULT_MV_MAX_IN_FLIGHT)
    if isinstance(raw_max_in_flight, bool) or type(raw_max_in_flight) is not int or not 1 <= raw_max_in_flight <= MAX_MV_MAX_IN_FLIGHT:
        raise ValueError(f'rpgmaker_mv.max_in_flight must be an integer from 1 to {MAX_MV_MAX_IN_FLIGHT}.')
    max_in_flight = raw_max_in_flight
    mv_budget: dict[str, int | None] = {}
    for name in ('max_total_attempts_per_run', 'max_elapsed_seconds'):
        raw_val = section.get(name)
        if raw_val is None or (raw_val == 0 and not isinstance(raw_val, bool)):
            mv_budget[name] = None
        elif isinstance(raw_val, bool) or type(raw_val) is not int or not 1 <= raw_val <= SUGARCUBE_RUN_BUDGET_MAX:
            raise ValueError(f'rpgmaker_mv.{name} must be 0/null or an integer from 1 to {SUGARCUBE_RUN_BUDGET_MAX}.')
        else:
            mv_budget[name] = raw_val
    scope_value = section.get('occurrence_scope_file', '')
    if not isinstance(scope_value, str):
        raise ValueError('rpgmaker_mv.occurrence_scope_file must be a path string or empty.')
    scope_file = _path(scope_value, base, 'rpgmaker_mv.occurrence_scope_file') if scope_value.strip() else None
    context_meta_value = section.get('context_metadata_file', '')
    if not isinstance(context_meta_value, str):
        raise ValueError('rpgmaker_mv.context_metadata_file must be a path string or empty.')
    context_meta_file = (
        _path(context_meta_value, base, 'rpgmaker_mv.context_metadata_file')
        if context_meta_value.strip()
        else None
    )
    fields_value = section.get('display_fields', [])
    if not isinstance(fields_value, list):
        raise ValueError('rpgmaker_mv.display_fields must be a list.')
    display_fields = parse_display_fields(fields_value)
    history_value = section.get('reviewed_history_file', '')
    if not isinstance(history_value, str):
        raise ValueError('rpgmaker_mv.reviewed_history_file must be a path string or empty.')
    history_file = _path(history_value, base, 'rpgmaker_mv.reviewed_history_file') if history_value.strip() else None
    window = load_approved_support_window(window_file)
    return MvProjectConfig(
        source, target, window_file, window,
        scope_file, context_meta_file, display_fields, history_file, reuse, max_in_flight,
        **mv_budget,
    )


_MV_SUPPORTED_OPERATIONS = frozenset({
    'doctor', 'mv-compatibility', 'translate-preflight', 'coverage-status', 'coverage-review-import', 'build',
    'submit', 'recover-submit', 'status', 'download', 'probe', 'estimate-cost',
    'split', 'build-retry', 'merge-retry', 'quality-ack', 'quality-unack',
    'sync-start', 'sync-resume', 'sync-status', 'sync-cancel', 'sync-pause', 'sync-derive',
    'sync-keywords', 'export-keywords', 'review-keywords', 'merge-keywords-to-glossary',
    'bootstrap-source-index', 'bootstrap-rag', 'check', 'apply', 'quality-report',
    'usage-report', 'usage-import',
})

SUGARCUBE_BATCH_MANIFEST_KIND = 'sugarcube_gemini_batch_offline'
SUGARCUBE_BATCH_RECOVERY_OPERATIONS = frozenset({
    'sugarcube-batch-collect', 'sugarcube-batch-retry', 'sugarcube-batch-sync',
})
SUGARCUBE_REVISION_OPERATIONS = frozenset({'sugarcube-query', 'sugarcube-revise'})
_SUGARCUBE_BATCH_SHARED_OPERATIONS = frozenset({'submit', 'recover-submit', 'status', 'download'})
_SUGARCUBE_ONLY_MANIFEST_OPERATIONS = SUGARCUBE_BATCH_RECOVERY_OPERATIONS | {'sugarcube-batch-verify'}
_SUGARCUBE_ONLY_BATCH_OPERATIONS = _SUGARCUBE_ONLY_MANIFEST_OPERATIONS | {'sugarcube-batch-build'}
_SUGARCUBE_BATCH_MANIFEST_REQUIRED = _SUGARCUBE_BATCH_SHARED_OPERATIONS | _SUGARCUBE_ONLY_MANIFEST_OPERATIONS
SUGARCUBE_BATCH_MANIFEST_OPERATIONS = _SUGARCUBE_BATCH_MANIFEST_REQUIRED | SUGARCUBE_REVISION_OPERATIONS | {'check', 'apply'}

_SUGARCUBE_SUPPORTED_OPERATIONS = frozenset({
    'doctor', 'translate-preflight', 'coverage-status', 'coverage-review-import',
    'sync-start', 'sync-resume', 'sync-status', 'sync-cancel', 'sync-derive',
    'check', 'apply', 'usage-report', 'usage-import',
    'sugarcube-batch-build', *_SUGARCUBE_BATCH_MANIFEST_REQUIRED,
    'sugarcube-keywords', 'merge-keywords-to-glossary',
    'sugarcube-macro-draft', 'sugarcube-macro-preview', 'sugarcube-macro-publish',
    *SUGARCUBE_REVISION_OPERATIONS,
})


def sugarcube_batch_manifest_path(target: str | Path) -> Path | None:
    """Recognize an explicit Batch package by kind; verification belongs to the lifecycle commands."""
    if not target:
        return None
    try:
        path = Path(target).expanduser().resolve()
        if path.is_dir():
            path /= 'manifest.json'
        manifest = _load_json(path)
    except (OSError, ValueError, RuntimeError):
        return None
    return path if isinstance(manifest, dict) and manifest.get('kind') == SUGARCUBE_BATCH_MANIFEST_KIND else None


def engine_supports_operation(engine: str, operation: str, *, manifest_kind: str | None = None) -> bool:
    """List operations for an engine, or check a target when a kind is supplied.

    An empty kind means no Batch manifest, which still permits a durable run target.
    """
    if manifest_kind == SUGARCUBE_BATCH_MANIFEST_KIND:
        return engine == 'sugarcube' and operation in SUGARCUBE_BATCH_MANIFEST_OPERATIONS
    if engine != 'sugarcube' and operation in (_SUGARCUBE_ONLY_BATCH_OPERATIONS | SUGARCUBE_REVISION_OPERATIONS):
        return False
    if engine == 'sugarcube' and manifest_kind is not None:
        if operation in _SUGARCUBE_BATCH_MANIFEST_REQUIRED:
            return False
        if manifest_kind and operation in SUGARCUBE_BATCH_MANIFEST_OPERATIONS:
            return False
    return (
        engine == 'renpy'
        or (engine == 'rpgmaker_mv' and operation in _MV_SUPPORTED_OPERATIONS)
        or (engine == 'sugarcube' and operation in _SUGARCUBE_SUPPORTED_OPERATIONS)
    )


def require_engine_operation(
    config: Mapping[str, Any], operation: str, *, config_file: str | Path | None = None,
    game_root: str | Path | None = None, manifest_kind: str = '',
) -> None:
    """Reject mismatched materials, artifact kinds and unsupported routes before execution.

    Only project-material routes need this check. Doctor, job queries and
    independent package/index operations remain available without interpreting
    the selected project's game text.
    """
    if config_file is not None:
        config = resolve_project_configuration(config, config_file)
    if config_file is not None and operation in {
        'prepare', 'bootstrap-work', 'generate-template', 'legacy-sync',
        'build', 'build-keywords', 'build-revisions', 'translate-preflight',
        'sync-start', 'sync-resume', 'sync-derive', 'sync-keywords', 'sync-revisions',
        'bootstrap-rag', 'bootstrap-source-index', 'coverage-status', 'coverage-review-import',
        'export-revision-corpus', 'export-project-snapshot', 'work-export',
        'project-analysis-build-structure', 'project-analysis-generate',
    }:
        issue = detect_project_engine_mismatch(config, config_file, game_root=game_root)
        if issue is not None:
            raise ProjectEngineMismatchError(issue)
    engine = project_engine(config)
    if not engine_supports_operation(engine, operation, manifest_kind=manifest_kind):
        if engine != 'sugarcube':
            if manifest_kind == SUGARCUBE_BATCH_MANIFEST_KIND:
                raise ValueError('Open the SugarCube project that owns this Batch manifest.')
            if operation in _SUGARCUBE_ONLY_BATCH_OPERATIONS:
                raise ValueError('Select a SugarCube project to use SugarCube Batch commands.')
            if operation in SUGARCUBE_REVISION_OPERATIONS:
                raise ValueError('Select a SugarCube project to query or revise stored translations.')
        if engine == 'sugarcube':
            if operation in _SUGARCUBE_BATCH_MANIFEST_REQUIRED:
                raise ValueError(f'{operation} requires an explicit SugarCube Batch manifest.')
            raise ValueError(f'SugarCube does not support {operation}; use durable Sync or sugarcube-batch-build.')
        raise ValueError(f"RPG Maker MV narrative mode does not support {operation}; use translation Batch or durable Sync (check -> apply).")
    if engine == 'rpgmaker_mv' and config_file is not None and operation in {
        'build', 'submit', 'sync-start', 'sync-resume', 'sync-derive', 'sync-keywords', 'bootstrap-rag', 'bootstrap-source-index',
    }:
        from .project_setup import mv_project_setup_status
        missing = mv_project_setup_status(config, config_file)['missing']
        if missing:
            raise MvProjectSetupRequiredError('MV project preparation requires: ' + ', '.join(missing))


def mv_material_revision(config: Mapping[str, Any], config_file: str | Path) -> tuple:
    """Cheap GUI invalidation only; execution always hashes authoritative bytes.

    Include paths, file sets and stat revisions so a source/window edit cannot
    leave a late doctor/preflight callback attached to apparently current UI.
    No provider, JSON data parsing or game writes occur here.
    """
    config = resolve_project_configuration(config, config_file)
    if project_engine(config) != 'rpgmaker_mv':
        return ()
    try:
        settings = read_mv_project_config(config, config_file)
        paths = {settings.window_file,
                 settings.target_root / 'translation_context' / 'coverage_review.json'}
        if settings.occurrence_scope_file is not None:
            paths.add(settings.occurrence_scope_file)
        if settings.context_metadata_file is not None:
            paths.add(settings.context_metadata_file)
        if settings.reviewed_history_file is not None:
            paths.add(settings.reviewed_history_file)
        for root in (settings.source_root, settings.target_root):
            paths.update((root / 'data').rglob('*.json'))
            paths.update(root / relative for relative in settings.window.material_sha256)
            paths.add(root / 'js' / 'rmmz_core.js')
        revisions = []
        for path in sorted(paths):
            try:
                stat = path.stat()
                revisions.append((str(path), stat.st_mtime_ns, stat.st_size))
            except OSError:
                revisions.append((str(path), None, None))
        return tuple(revisions)
    except (ValueError, OSError, TypeError) as exc:
        return ('invalid_mv_material', str(exc))
