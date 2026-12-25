"""GUI helpers for displaying the workspace games registry."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import textwrap
from typing import Any

from execution.games_registry import (
    ENGINES,
    GAMES_MD_FILENAME,
    TRANSLATION_STATUSES,
    WORKSPACE_REQUIRED_MESSAGE,
    default_registry_path,
    default_workspace_root,
    discover_new_project_paths,
    format_doctor_mode_label,
    format_layout_status_label,
    get_registry_preferences,
    load_registry,
    resolve_doctor_mode,
    resolve_layout_status,
    source_site_name,
)
from translator_runtime import canonical_abs_path, resolve_effective_game_root

# Table column presets live in games_registry_table (EUI + Carbon resource list).
# Re-export for older imports.
from gui_qt.widgets.games_registry_table import (
    REGISTRY_PREF_TABLE_COLUMN_WIDTHS as REGISTRY_PREF_TABLE_COLUMN_WIDTHS,
    REGISTRY_PREF_TABLE_COLUMN_WIDTHS_LEGACY as REGISTRY_PREF_TABLE_COLUMN_WIDTHS_LEGACY,
    REGISTRY_TABLE_COLUMNS as REGISTRY_TABLE_COLUMNS,
    REGISTRY_TABLE_DEFAULT_WIDTHS as REGISTRY_TABLE_DEFAULT_WIDTHS,
    REGISTRY_TABLE_PATH_COLUMN as REGISTRY_TABLE_PATH_COLUMN,
)

REGISTRY_SORT_NAME_ASC = "name_asc"
REGISTRY_SORT_NAME_DESC = "name_desc"
REGISTRY_SORT_PATH_ASC = "path_asc"
REGISTRY_SORT_TRANSLATION = "translation"
REGISTRY_SORT_LAST_REFRESH = "last_refresh"
REGISTRY_TRANSLATION_FILTER_UNFINISHED = "仅未完成"

REGISTRY_SORT_OPTIONS: tuple[tuple[str, str], ...] = (
    (REGISTRY_SORT_NAME_ASC, "名称 A→Z"),
    (REGISTRY_SORT_NAME_DESC, "名称 Z→A"),
    (REGISTRY_SORT_PATH_ASC, "路径"),
    (REGISTRY_SORT_TRANSLATION, "翻译状态"),
    (REGISTRY_SORT_LAST_REFRESH, "最近刷新"),
)

REGISTRY_PREF_AUTO_DISCOVER = "auto_discover_on_open"
REGISTRY_STATUS_SUMMARY_MAX_CHARS = 64
REGISTRY_STATUS_MESSAGE_MAX_CHARS = 160
REGISTRY_STATUS_TOOLTIP_MAX_CHARS = 800


@dataclass(frozen=True)
class RegistryRow:
    project_id: str
    name: str
    path: str
    version: str
    layout_status: str
    play_status: str
    translation_status: str
    notes: str
    engine: str
    in_renpy_pipeline: bool
    work_dir: str

    source_url: str = ""
    source_site: str = ""
    translation_progress: str = ""
    auto_summary: str = ""
    translation_status_source: str = ""
    doctor_mode: str = ""
    last_refresh_at: str = ""

    @property
    def tooltip(self) -> str:
        parts: list[str] = []
        source_hint = _translation_status_source_label(self.translation_status_source)
        if source_hint:
            parts.append(source_hint)
        if self.auto_summary:
            parts.append(self.auto_summary)
        if self.notes:
            parts.append(self.notes)
        if self.engine and self.engine != "renpy":
            parts.append(f"引擎：{self.engine}")
        if not self.in_renpy_pipeline:
            parts.append("不纳入 Ren'Py 汉化流程")
        return "\n".join(part for part in parts if part.strip())


def resolve_registry_path(workspace_root: Path | None = None) -> Path:
    if workspace_root is None:
        workspace_root = default_workspace_root()
    if workspace_root is None:
        raise ValueError(WORKSPACE_REQUIRED_MESSAGE)
    return default_registry_path(workspace_root)


def format_auto_summary(auto: dict[str, Any]) -> str:
    if not auto:
        return ""
    parts: list[str] = []
    tl_files = auto.get("tl_rpy_files")
    if isinstance(tl_files, int) and tl_files > 0:
        parts.append(f"翻译文件 {tl_files} 个")
    pending = auto.get("pending_tasks")
    if isinstance(pending, int):
        parts.append(f"待译 {pending} 条")
    pct = auto.get("dialogue_translated_pct")
    if isinstance(pct, (int, float)):
        parts.append(f"对话约 {pct}% 已译")
    refresh_mode = auto.get("refresh_mode")
    if refresh_mode == "deep":
        parts.append("深度扫描（含 doctor）")
    elif refresh_mode == "lite":
        parts.append("快速扫描")
    if auto.get("glossary"):
        parts.append(f"术语：{auto['glossary']}")
    batch_summary = auto.get("last_batch_summary")
    if isinstance(batch_summary, str) and batch_summary.strip():
        parts.append(batch_summary.strip())
    return "；".join(parts)


def format_translation_progress(auto: dict[str, Any]) -> str:
    """Compact optional-column summary from existing scan fields."""
    parts: list[str] = []
    pct = auto.get("dialogue_translated_pct")
    if isinstance(pct, (int, float)) and not isinstance(pct, bool):
        parts.append(f"{pct:g}%")
    pending = auto.get("pending_tasks")
    if isinstance(pending, int) and not isinstance(pending, bool):
        parts.append(f"待译 {pending}")
    return " · ".join(parts)


def resolve_project_work_dir(workspace_root: Path, project_path: str) -> Path:
    project_root = workspace_root / Path(project_path.replace("\\", "/"))
    return Path(canonical_abs_path(resolve_effective_game_root(str(project_root))))


def _translation_status_source_label(source: str) -> str:
    if source == "manual":
        return "翻译状态：人工维护（快速/深度刷新均不会改写）"
    if source == "doctor":
        return "翻译状态：由深度刷新推断"
    if source == "scan":
        return "翻译状态：由快速刷新推断"
    if source == "batch":
        return "翻译状态：由最近批次更新"
    return ""


def registry_row_from_project(workspace_root: Path, project: dict[str, Any]) -> RegistryRow:
    path = str(project.get("path") or "").strip()
    auto = project.get("auto") if isinstance(project.get("auto"), dict) else {}
    engine = str(project.get("engine") or auto.get("engine") or "renpy")
    status_source = str(project.get("translation_status_source") or "")
    source_url = str(project.get("source_url") or "").strip()
    return RegistryRow(
        project_id=str(project.get("id") or ""),
        name=str(project.get("name") or ""),
        path=path,
        version=str(project.get("version") or "待确认"),
        layout_status=format_layout_status_label(resolve_layout_status(project)),
        play_status=str(project.get("play_status") or "待确认"),
        translation_status=str(project.get("translation_status") or "待确认"),
        notes=str(project.get("notes") or ""),
        engine=engine,
        in_renpy_pipeline=bool(project.get("in_renpy_pipeline", True)),
        work_dir=resolve_project_work_dir(workspace_root, path).as_posix() if path else "",
        source_url=source_url,
        source_site=source_site_name(source_url) or source_url,
        translation_progress=format_translation_progress(auto),
        auto_summary=format_auto_summary(auto),
        translation_status_source=status_source,
        doctor_mode=format_doctor_mode_label(resolve_doctor_mode(project)),
        last_refresh_at=str(auto.get("last_refresh_at") or ""),
    )


def find_project_id_for_game_root(
    *,
    workspace_root: Path,
    game_root: Path | str | None,
    registry_path: Path | None = None,
) -> str | None:
    if game_root is None:
        return None
    try:
        registry_file = registry_path or resolve_registry_path(workspace_root)
        if not registry_file.is_file():
            return None
        registry_data = load_registry(registry_file)
    except (OSError, ValueError):
        return None
    projects = registry_data.get("projects")
    if not isinstance(projects, list):
        return None
    for project in projects:
        if not isinstance(project, dict) or not project.get("path"):
            continue
        row = registry_row_from_project(workspace_root, project)
        if row_matches_game_root(row, game_root):
            return row.project_id or None
    return None


def load_registry_rows(
    *,
    workspace_root: Path | None = None,
    registry_path: Path | None = None,
) -> tuple[list[RegistryRow], str]:
    workspace = workspace_root if workspace_root is not None else default_workspace_root()
    if workspace is None:
        return [], "工作区未设置。请先选择工作区目录后再扫描或导入项目。"
    try:
        registry_file = registry_path or resolve_registry_path(workspace)
    except ValueError as exc:
        return [], str(exc)
    try:
        exists = registry_file.is_file()
    except OSError as exc:
        return [], f"无法读取 {registry_file.name}：{exc}"
    if not exists:
        games_md = Path(workspace) / GAMES_MD_FILENAME
        if games_md.is_file():
            return [], (
                f"未找到 {registry_file.name}。"
                f"可在「维护」中「从 GAMES.md 导入」，或「扫描新项目」从 Game_* 目录创建总表。"
            )
        return [], (
            f"未找到 {registry_file.name}。"
            f"可在「维护」中「扫描新项目」发现 Game_* 目录，或先准备 {GAMES_MD_FILENAME} 后导入。"
        )

    try:
        registry = load_registry(registry_file)
    except (OSError, ValueError) as exc:
        return [], f"无法读取 {registry_file.name}：{exc}"
    projects = registry.get("projects")
    if not isinstance(projects, list) or not projects:
        return [], (
            f"{registry_file.name} 中没有项目记录。"
            f"可在「维护」中「扫描新项目」或「从 GAMES.md 导入」。"
        )

    rows = [
        registry_row_from_project(Path(workspace), project)
        for project in projects
        if isinstance(project, dict) and project.get("path")
    ]
    rows.sort(key=lambda row: row.name.lower())
    summary = str(registry.get("update_summary") or "").strip()
    return rows, summary


def row_matches_game_root(row: RegistryRow, game_root: Path | str | None) -> bool:
    if game_root is None or not row.work_dir:
        return False
    current = canonical_abs_path(str(game_root))
    target = canonical_abs_path(row.work_dir)
    return current == target


def count_undiscovered_projects(
    *,
    workspace_root: Path,
    registry_path: Path | None = None,
) -> int:
    try:
        registry_file = registry_path or resolve_registry_path(workspace_root)
        if not registry_file.is_file():
            registry_data: dict[str, Any] = {"projects": []}
        else:
            registry_data = load_registry(registry_file)
        return len(discover_new_project_paths(workspace_root, registry_data))
    except (OSError, ValueError):
        return 0


def load_registry_preferences(
    *,
    workspace_root: Path | None = None,
    registry_path: Path | None = None,
) -> dict[str, Any]:
    workspace = workspace_root if workspace_root is not None else default_workspace_root()
    if workspace is None:
        return {}
    try:
        registry_file = registry_path or resolve_registry_path(workspace)
        if not registry_file.is_file():
            return {}
        return get_registry_preferences(load_registry(registry_file))
    except (OSError, ValueError):
        return {}


def _row_search_blob(row: RegistryRow) -> str:
    return " ".join(
        (
            row.name,
            row.path,
            row.version,
            row.layout_status,
            row.play_status,
            row.translation_status,
            row.source_url,
            row.source_site,
            row.translation_progress,
            row.notes,
            row.engine,
            row.doctor_mode,
            row.auto_summary,
            row.last_refresh_at,
        )
    ).lower()


def is_row_unfinished(row: RegistryRow) -> bool:
    """Return True when a registry row's translation status is not marked completed."""
    status = str(row.translation_status or "").strip()
    return not status.startswith("已完成")


def is_row_queue_eligible_renpy(row: RegistryRow) -> bool:
    """Return True when a registry row is eligible for the Ren'Py background queue."""
    engine = str(row.engine or "renpy").strip().lower()
    return bool(row.in_renpy_pipeline) and engine == "renpy" and bool(
        row.project_id or row.work_dir
    )


def filter_and_sort_registry_rows(
    rows: list[RegistryRow],
    *,
    search_text: str = "",
    engine_filter: str = "",
    translation_filter: str = "",
    sort_key: str = REGISTRY_SORT_NAME_ASC,
) -> list[RegistryRow]:
    filtered = list(rows)
    query = search_text.strip().lower()
    if query:
        filtered = [row for row in filtered if query in _row_search_blob(row)]

    engine_value = engine_filter.strip().lower()
    if engine_value and engine_value != "all":
        filtered = [row for row in filtered if row.engine.lower() == engine_value]

    translation_value = translation_filter.strip()
    if translation_value == REGISTRY_TRANSLATION_FILTER_UNFINISHED:
        filtered = [row for row in filtered if is_row_unfinished(row)]
    elif translation_value and translation_value != "全部":
        filtered = [
            row for row in filtered if row.translation_status == translation_value
        ]

    if sort_key == REGISTRY_SORT_NAME_DESC:
        filtered.sort(key=lambda row: row.name.lower(), reverse=True)
    elif sort_key == REGISTRY_SORT_PATH_ASC:
        filtered.sort(key=lambda row: row.path.lower())
    elif sort_key == REGISTRY_SORT_TRANSLATION:
        filtered.sort(key=lambda row: row.translation_status)
    elif sort_key == REGISTRY_SORT_LAST_REFRESH:
        filtered.sort(key=lambda row: row.last_refresh_at, reverse=True)
    else:
        filtered.sort(key=lambda row: row.name.lower())
    return filtered


def registry_engine_filter_options() -> list[tuple[str, str]]:
    return [("all", "全部引擎"), *[(engine, engine) for engine in sorted(ENGINES)]]


def registry_translation_filter_options() -> list[str]:
    return [
        "全部",
        REGISTRY_TRANSLATION_FILTER_UNFINISHED,
        *sorted(TRANSLATION_STATUSES),
    ]


def compact_registry_summary(
    summary: str,
    *,
    max_chars: int = REGISTRY_STATUS_SUMMARY_MAX_CHARS,
) -> str:
    """Collapse whitespace and bound a registry summary for single-bar display."""
    normalized = " ".join(str(summary or "").split()).strip()
    if not normalized or max_chars <= 0 or len(normalized) <= max_chars:
        return normalized
    if max_chars == 1:
        return "…"
    return f"{normalized[: max_chars - 1].rstrip()}…"


def format_registry_status_tooltip(
    summary: str,
    *,
    max_chars: int = REGISTRY_STATUS_TOOLTIP_MAX_CHARS,
    line_width: int = 56,
) -> str:
    """Wrap and cap full registry summary text for hover tooltip display."""
    bounded = compact_registry_summary(summary, max_chars=max_chars)
    if not bounded:
        return ""
    if line_width <= 0 or len(bounded) <= line_width:
        return bounded
    return textwrap.fill(
        bounded,
        width=line_width,
        break_long_words=True,
        break_on_hyphens=False,
    )


def format_registry_status_message(
    row_count: int,
    summary: str,
    *,
    missing_message: str = "",
    visible_count: int | None = None,
    max_summary_chars: int = REGISTRY_STATUS_SUMMARY_MAX_CHARS,
) -> str:
    if missing_message:
        return missing_message
    if row_count <= 0:
        return "工作区项目总览：暂无记录。"
    if visible_count is not None and visible_count < row_count:
        message = f"工作区项目总览：显示 {visible_count} / {row_count} 个项目。"
    else:
        message = f"工作区项目总览：共 {row_count} 个项目。"
    compact = compact_registry_summary(summary, max_chars=max_summary_chars)
    if compact:
        message = f"{message} {compact}"
    return message