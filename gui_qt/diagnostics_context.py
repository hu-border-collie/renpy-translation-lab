"""Diagnostics context for the advanced diagnostics tab."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Callable

from engine_adapters.project_config import engine_supports_operation
from providers import model_usage_ledger
from quality_review import translation_plan
from execution.external_translation_work import is_work_manifest
from quality_review.keyword_glossary_merge import build_merge_keywords_cli_command

from gui_qt.workflows.batch_workflow_support import (
    build_recover_submit_cli_args,
    build_submit_cli_args,
    format_cost_estimate_facts,
    format_non_chinese_rules_facts,
    get_uncertain_submit_kind,
    load_uncertain_submit_facts_from_manifest,
)
from .user_copy import (
    BATCH_CHECK_WORKFLOW_COPY,
    BOOTSTRAP_PROGRESS_COPY,
    EXTERNAL_WORK_COPY,
    EXTERNAL_WORK_PRESERVED_COPY,
    FINAL_REVIEW_SYNC_COMMAND_LABEL,
    REVIEW_RETRY_COPY,
    MODEL_CONFIG_MIGRATION_COPY,
    MODEL_PROFILES_PAGE_COPY,
    DURABLE_SYNC_COPY,
    DURABLE_SYNC_RUN_COPY,
    REPAIR_RECOVERY_COPY,
    DOCTOR_RUN_COPY,
    ISOLATED_PROJECT_RUN_COPY,
    QUEUE_MANAGEMENT_COPY,
    PROJECT_ANALYSIS_COPY,
    SUGARCUBE_PROJECT_COPY,
    SYNC_REVISION_COPY,
    QUALITY_REPORT_EXPORT_LABEL,
    TRANSLATION_PLAN_COPY,
    TRANSLATION_PREFLIGHT_COPY,
    USAGE_LEDGER_COPY,
    VERSION_ASSET_COPY,
    format_notice_fact,
    format_usage_ledger_facts,
    format_job_fact,
    format_job_state_fact,
    format_manifest_path_fact,
    format_package_dir_fact,
    format_safety_fact,
    manifest_mode_label,
)


@dataclass(frozen=True)
class DiagnosticsPathEntry:
    label: str
    path: str


@dataclass(frozen=True)
class DiagnosticsCommand:
    label: str
    command: str


@dataclass(frozen=True)
class DiagnosticsContext:
    status: str
    heading: str
    message: str
    facts: list[str]
    paths: list[DiagnosticsPathEntry]
    commands: list[DiagnosticsCommand]
    manifest_json_preview: str


STANDARD_REPORT_FILES = (
    ("check_failures.jsonl", "检查失败明细"),
    ("failures.jsonl", "翻译失败明细"),
    ("apply_failure_report.json", "写回失败报告"),
    ("requests.jsonl", "批量请求"),
    ("results.jsonl", "批量结果"),
    ("last_status_snapshot.json", "最近状态快照"),
)


def is_windows_style_path(path: str) -> bool:
    return bool(
        re.match(r"^[A-Za-z]:", path)
        or path.startswith("\\\\")
        or "\\" in path
    )


def parent_directory(path: str) -> str:
    if not path:
        return ""
    if is_windows_style_path(path):
        parent = str(PureWindowsPath(path).parent)
    else:
        parent = str(PurePosixPath(path).parent)
    return parent if parent and parent != "." else ""


def join_directory_file(directory: str, filename: str) -> str:
    if is_windows_style_path(directory):
        return str(PureWindowsPath(directory) / filename)
    return str(PurePosixPath(directory) / filename)


def _canonical_compare_path(path: str) -> str:
    if not path:
        return ""
    if is_windows_style_path(path):
        return str(PureWindowsPath(path)).replace("/", "\\").lower()
    return os.path.normcase(os.path.abspath(path))


def _default_path_exists(path: str) -> bool:
    try:
        return Path(path).exists()
    except OSError:
        return False


def quote_cli_arg(value: str) -> str:
    if value == "" or any(char in value for char in ' \t"&'):
        return f'"{value}"'
    return value


def format_cli_command(python_exe: str, script_path: str, args: list[str]) -> str:
    parts = [quote_cli_arg(python_exe), quote_cli_arg(script_path)]
    parts.extend(quote_cli_arg(arg) for arg in args)
    return " ".join(parts)


def resolve_package_dir(manifest_path: str, manifest: dict[str, object] | None = None) -> str:
    parent = parent_directory(manifest_path)
    if parent:
        return parent
    if manifest:
        package_dir = manifest.get("_package_dir")
        if isinstance(package_dir, str) and package_dir.strip():
            return package_dir
    return ""


def manifest_for_preview(manifest: dict[str, object]) -> dict[str, object]:
    preview: dict[str, object] = {}
    for key, value in manifest.items():
        if key in {"chunks", "files"}:
            continue
        preview[key] = value

    plan = manifest.get("translation_plan")
    if isinstance(plan, dict):
        preview["translation_plan"] = {
            "schema_version": plan.get("schema_version"),
            "plan_id": plan.get("plan_id"),
            "execution_strategy": plan.get("execution_strategy"),
            "plan_fingerprint": plan.get("plan_fingerprint"),
            "source_identity": plan.get("source_identity"),
            "request_count": len(plan.get("request_summaries") or []),
            "diagnostics": manifest.get("translation_plan_diagnostics") or {},
        }

    files = manifest.get("files")
    chunks = manifest.get("chunks")
    summary = manifest.get("summary")
    file_count = len(files) if isinstance(files, dict) else 0
    chunk_count = len(chunks) if isinstance(chunks, list) else 0
    if isinstance(summary, dict):
        if not file_count and isinstance(summary.get("file_count"), int):
            file_count = summary["file_count"]
        if not chunk_count and isinstance(summary.get("chunk_count"), int):
            chunk_count = summary["chunk_count"]
    if file_count or chunk_count:
        preview["_preview_note"] = (
            f"预览已省略条目明细（{chunk_count} 块 / {file_count} 个文件）"
        )
    return preview


def format_manifest_json_preview(
    manifest: dict[str, object],
    *,
    max_chars: int = 48_000,
) -> str:
    if not manifest:
        return ""
    preview = manifest_for_preview(manifest)
    try:
        text = json.dumps(preview, ensure_ascii=False, indent=2)
    except TypeError:
        text = str(preview)
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def collect_existing_report_paths(
    package_dir: str,
    manifest: dict[str, object],
    *,
    path_exists: Callable[[str], bool] | None = None,
) -> list[DiagnosticsPathEntry]:
    exists = path_exists or _default_path_exists
    entries: list[DiagnosticsPathEntry] = []
    seen: set[str] = set()

    def add(label: str, path: str) -> None:
        if not path:
            return
        normalized = _canonical_compare_path(path)
        if normalized in seen or not exists(path):
            return
        seen.add(normalized)
        entries.append(DiagnosticsPathEntry(label=label, path=path))

    if package_dir:
        for filename, label in STANDARD_REPORT_FILES:
            add(label, join_directory_file(package_dir, filename))

    report_path = manifest.get("last_check_report_path")
    if isinstance(report_path, str) and report_path.strip():
        add("最近检查报告", report_path.strip())

    return entries


def model_config_migration_commands(*, python_exe: str, script_path: str) -> list[DiagnosticsCommand]:
    """Locate the migration CLI beside the entrypoint, independent of terminal cwd."""
    if not script_path:
        return []
    return [
        DiagnosticsCommand(
            label=MODEL_CONFIG_MIGRATION_COPY[action],
            command=format_cli_command(
                python_exe,
                join_directory_file(parent_directory(script_path), "providers/model_config_migration.py"),
                [action, "--config", "<CONFIG_COPY>", *extra, "--json"],
            ),
        )
        for action, extra in (
            ("preview", []),
            ("migrate", ["--expected-fingerprint", "<SOURCE_FINGERPRINT>", "--stage-only"]),
            ("rollback", ["--report", "<MIGRATION_REPORT>"]),
        )
    ]


def model_catalog_commands(*, python_exe: str, script_path: str) -> list[DiagnosticsCommand]:
    """Expose the same explicit, read-only discovery used by model settings."""
    if not script_path:
        return []
    return [DiagnosticsCommand(
        label=MODEL_PROFILES_PAGE_COPY["model_catalog_command"],
        command=format_cli_command(
            python_exe, script_path,
            ["profiles-list-models", "--profile", "<PROFILE_ID>", "--output", "json"],
        ),
    )]


def doctor_cli_args(config_file: str | Path) -> list[str]:
    """Request the read-only structured report for one saved configuration."""
    return ["doctor", "--output", "json", "--non-interactive", "--config-file", str(config_file)]


def _doctor_commands(python_exe: str, batch_script_path: str) -> list[DiagnosticsCommand]:
    if not batch_script_path:
        return []
    return [DiagnosticsCommand(
        label=DOCTOR_RUN_COPY["command"],
        command=format_cli_command(python_exe, batch_script_path, doctor_cli_args("<CONFIG.json>")),
    )]


def _isolated_project_run_commands(
    python_exe: str, batch_script_path: str
) -> list[DiagnosticsCommand]:
    if not batch_script_path:
        return []
    return [
        DiagnosticsCommand(
            label=ISOLATED_PROJECT_RUN_COPY["run_config"],
            command=format_cli_command(
                python_exe,
                batch_script_path,
                [
                    "project-run-config",
                    "--project-id",
                    "<PROJECT_ID>",
                    "--workspace",
                    "<WORKSPACE_ROOT>",
                    "--output",
                    "json",
                ],
            ),
        ),
        DiagnosticsCommand(
            label=ISOLATED_PROJECT_RUN_COPY["preflight"],
            command=format_cli_command(
                python_exe,
                batch_script_path,
                [
                    "translate-preflight",
                    "--project-root",
                    "<PROJECT_ROOT>",
                    "--strategy",
                    "sync",
                    "--output",
                    "json",
                ],
            ),
        ),
        DiagnosticsCommand(
            label=ISOLATED_PROJECT_RUN_COPY["doctor"],
            command=format_cli_command(
                python_exe,
                batch_script_path,
                [
                    "doctor",
                    "--run-config",
                    "<RUN_CONFIG.json>",
                    "--output",
                    "json",
                    "--non-interactive",
                ],
            ),
        ),
    ]


def _queue_management_commands(
    python_exe: str, batch_script_path: str
) -> list[DiagnosticsCommand]:
    if not batch_script_path:
        return []
    entries = (
        ("create", ["queue-create", "--mode", "prepare_and_translate", "--project-id", "<PROJECT_ID>", "--workspace", "<WORKSPACE_ROOT>", "--model", "<PROFILE>", "--max-cost", "<USD>", "--local-only", "--template-protection", "isolate", "--output", "json"]),
        ("prepare", ["queue-prepare", "--project-root", "<PROJECT_ROOT>", "--local-only", "--output", "json"]),
        ("translate", ["queue-translate", "--project-root", "<PROJECT_ROOT>", "--client-token", "<CLIENT_TOKEN>", "--profile", "<PROFILE>", "--output", "json"]),
        ("check", ["queue-check", "--project-root", "<PROJECT_ROOT>", "--run-id", "<RUN_ID>", "--output", "json"]),
        ("start", ["queue-start", "<JOB_ID>", "--output", "json"]),
        ("status", ["queue-status", "<JOB_ID>", "--output", "json"]),
        ("pause", ["queue-pause", "<JOB_ID>", "--output", "json"]),
        ("resume", ["queue-resume", "<JOB_ID>", "--start", "--output", "json"]),
        ("stop", ["queue-stop", "<JOB_ID>", "--output", "json"]),
        ("reorder", ["queue-reorder", "<JOB_ID>", "--item-id", "<ITEM_ID>", "--output", "json"]),
        ("skip", ["queue-skip", "<JOB_ID>", "<ITEM_ID>", "--output", "json"]),
        ("retry", ["queue-retry", "<JOB_ID>", "--ack-unknown-billing", "--output", "json"]),
    )
    return [
        DiagnosticsCommand(
            label=QUEUE_MANAGEMENT_COPY[key],
            command=format_cli_command(python_exe, batch_script_path, args),
        )
        for key, args in entries
    ]


def _translate_preflight_command(
    python_exe: str, batch_script_path: str
) -> DiagnosticsCommand | None:
    if not batch_script_path:
        return None
    return DiagnosticsCommand(
        label=TRANSLATION_PREFLIGHT_COPY["command_label"],
        command=format_cli_command(
            python_exe,
            batch_script_path,
            ["translate-preflight", "--strategy", "<STRATEGY>"],
        ),
    )


def _sync_quality_commands(python_exe: str, script: str) -> list[DiagnosticsCommand]:
    return [
        DiagnosticsCommand(
            label=DURABLE_SYNC_RUN_COPY[key],
            command=format_cli_command(
                python_exe, script, [command, '<CHECK_MANIFEST.json>', '--finding', '<ID>', '--output', 'json'],
            ),
        )
        for command, key in (('quality-ack', 'ack_warning'), ('quality-unack', 'unack_warning'))
    ]


def build_cli_commands(
    *,
    python_exe: str,
    batch_script_path: str,
    manifest_path: str,
    manifest: dict[str, object],
    submit_max_cost: float | None = None,
    engine: str = 'renpy',
) -> list[DiagnosticsCommand]:
    if translation_plan.manifest_source_engine(manifest) == 'rpgmaker_mv':
        engine = 'rpgmaker_mv'
    if engine == 'rpgmaker_mv' and (
        not manifest_path or (manifest.get('translation_plan') or {}).get('execution_strategy') != 'gemini_batch'
    ):
        return mv_cli_commands(
            python_exe,
            batch_script_path,
            manifest_path=manifest_path,
            manifest=manifest,
        )
    if is_work_manifest(manifest):
        return [DiagnosticsCommand(
            label=label,
            command=format_cli_command(python_exe, batch_script_path,
                                       [name, *([] if name == 'work-export' else [manifest_path]),
                                        *(['<SUBMISSION.json>'] if name == 'work-submit' else [])]),
        ) for name, label in EXTERNAL_WORK_COPY.items()] + [DiagnosticsCommand(
            label=EXTERNAL_WORK_PRESERVED_COPY,
            command=format_cli_command(python_exe, batch_script_path, ['work-export', '--include-preserved']),
        )]
    recovery_commands = [
        DiagnosticsCommand(
            label=BOOTSTRAP_PROGRESS_COPY["batch_history_command"],
            command=format_cli_command(
                python_exe, batch_script_path, ['bootstrap-rag', '--skip-prepare', '--output', 'json'],
            ),
        ),
        DiagnosticsCommand(
            label=BOOTSTRAP_PROGRESS_COPY["batch_history_retry_command"],
            command=format_cli_command(
                python_exe, batch_script_path,
                ['bootstrap-rag', '--skip-prepare', '--retry-unknown-rag', '<CONFIRMATION_TOKEN>', '--output', 'json'],
            ),
        ),
        DiagnosticsCommand(
            label=BOOTSTRAP_PROGRESS_COPY["source_index_retry_command"],
            command=format_cli_command(python_exe, batch_script_path, [
                'bootstrap-source-index', '--skip-prepare', '--retry-unknown-source-index',
                '<CONFIRMATION_TOKEN>', '--output', 'json',
            ]),
        ),
    ] if engine == "renpy" else []
    if engine == "renpy":
        recovery_commands.append(DiagnosticsCommand(
            label=REPAIR_RECOVERY_COPY["command"],
            command=format_cli_command(
                python_exe, batch_script_path, ["repair", "<REPORT.jsonl>", "--resume", "<RUN_DIR>"],
            ),
        ))
    if not manifest_path:
        commands = model_catalog_commands(python_exe=python_exe, script_path=batch_script_path)
        commands.extend(_doctor_commands(python_exe, batch_script_path))
        commands.extend(_isolated_project_run_commands(python_exe, batch_script_path))
        commands.extend(_queue_management_commands(python_exe, batch_script_path))
        commands.extend(recovery_commands)
        commands.extend(_sync_quality_commands(python_exe, batch_script_path))
        commands.append(DiagnosticsCommand(
            label='导出覆盖材料（Ren\'Py / MV）',
            command=format_cli_command(python_exe, batch_script_path,
                                       ['coverage-status', '--export-dir', '<OUTPUT_DIR>']),
        ))
        preflight = _translate_preflight_command(python_exe, batch_script_path)
        if preflight is not None:
            commands.append(preflight)
        commands.extend(
            model_config_migration_commands(
                python_exe=python_exe, script_path=batch_script_path
            )
        )
        commands.append(DiagnosticsCommand(
            label=EXTERNAL_WORK_COPY['work-export'],
            command=format_cli_command(python_exe, batch_script_path, ['work-export']),
        ))
        commands.append(DiagnosticsCommand(
            label=EXTERNAL_WORK_PRESERVED_COPY,
            command=format_cli_command(python_exe, batch_script_path, ['work-export', '--include-preserved']),
        ))
        return commands

    commands: list[DiagnosticsCommand] = [
        *recovery_commands,
        *_sync_quality_commands(python_exe, batch_script_path),
        *model_config_migration_commands(python_exe=python_exe, script_path=batch_script_path),
        *model_catalog_commands(python_exe=python_exe, script_path=batch_script_path),
        *_doctor_commands(python_exe, batch_script_path),
        *_isolated_project_run_commands(python_exe, batch_script_path),
        *_queue_management_commands(python_exe, batch_script_path),
        DiagnosticsCommand(
            label="项目检查（自动识别引擎并列出准备项）",
            command=format_cli_command(python_exe, batch_script_path, ["doctor"]),
        ),
    ]
    preflight = _translate_preflight_command(python_exe, batch_script_path)
    if preflight is not None:
        commands.append(preflight)
    if str(manifest.get("kind") or "").strip() == "review_index":
        index_dir = parent_directory(manifest_path)
        inputs = manifest.get("inputs")
        inputs = inputs if isinstance(inputs, dict) else {}
        corpus_meta = inputs.get("corpus_manifest")
        corpus_meta = corpus_meta if isinstance(corpus_meta, dict) else {}
        corpus_path = str(corpus_meta.get("path") or "").strip()
        if corpus_path:
            build_args = [
                "review-index-build",
                "--corpus",
                corpus_path,
                "--output-dir",
                index_dir,
            ]
            findings_meta = inputs.get("quality_findings")
            findings_path = (
                str(findings_meta.get("path") or "").strip()
                if isinstance(findings_meta, dict)
                else ""
            )
            if findings_path:
                build_args.extend(["--quality-findings", findings_path])
            records_meta = inputs.get("translation_records")
            records_path = (
                str(records_meta.get("path") or "").strip()
                if isinstance(records_meta, dict)
                else ""
            )
            if records_path:
                build_args.extend(["--translation-records", records_path])
            commands.append(
                DiagnosticsCommand(
                    label="逐条审校·重建索引",
                    command=format_cli_command(
                        python_exe,
                        batch_script_path,
                        build_args,
                    ),
                )
            )
        commands.extend(
            [
                DiagnosticsCommand(
                    label="逐条审校·状态",
                    command=format_cli_command(
                        python_exe,
                        batch_script_path,
                        ["review-index-status", "--index", manifest_path],
                    ),
                ),
                DiagnosticsCommand(
                    label="逐条审校·导出决定",
                    command=format_cli_command(
                        python_exe,
                        batch_script_path,
                        [
                            "review-decisions-export",
                            "--index",
                            manifest_path,
                            "--file",
                            join_directory_file(
                                index_dir, "review_decisions_roundtrip.jsonl"
                            ),
                        ],
                    ),
                ),
                DiagnosticsCommand(
                    label="逐条审校·导入决定",
                    command=format_cli_command(
                        python_exe,
                        batch_script_path,
                        [
                            "review-decisions-import",
                            "--index",
                            manifest_path,
                            "--file",
                            join_directory_file(
                                index_dir, "review_decisions_roundtrip.jsonl"
                            ),
                        ],
                    ),
                ),
            ]
        )
        return commands
    if engine in {'renpy', 'rpgmaker_mv'}:
        commands.append(DiagnosticsCommand(
            label=DURABLE_SYNC_RUN_COPY['query_retry_command'],
            command=format_cli_command(
                python_exe, batch_script_path, ['sync-start', '--retry-unknown-embedding', '<CONFIRMATION_TOKEN>'],
            ),
        ))
        commands.append(DiagnosticsCommand(
            label=DURABLE_SYNC_RUN_COPY['query_fresh_start_command'],
            command=format_cli_command(
                python_exe, batch_script_path, ['sync-start', '--client-token', '<NEW_TOKEN>'],
            ),
        ))
    commands.extend(
        [
        DiagnosticsCommand(
            label=DURABLE_SYNC_COPY['start'],
            command=format_cli_command(
                python_exe, batch_script_path, ['sync-start', '--run-id-file', '<NEW_JSON_FILE>']
            ),
        ),
        DiagnosticsCommand(
            label=DURABLE_SYNC_COPY['status'],
            command=format_cli_command(
                python_exe, batch_script_path, ['sync-status', '--latest']
            ),
        ),
        DiagnosticsCommand(
            label=DURABLE_SYNC_RUN_COPY['status_by_id'],
            command=format_cli_command(
                python_exe, batch_script_path, ['sync-status', '--run-id', '<RUN>', '--output', 'json']
            ),
        ),
        DiagnosticsCommand(
            label=DURABLE_SYNC_COPY['resume_frozen' if engine in {'renpy', 'rpgmaker_mv'} else 'resume'],
            command=format_cli_command(
                python_exe, batch_script_path, ['sync-resume', '<RUN>']
            ),
        ),
        *[
            DiagnosticsCommand(label=label, command=format_cli_command(python_exe, batch_script_path, args))
            for label, args in _mv_pause_commands() if engine == 'rpgmaker_mv'
        ],
        DiagnosticsCommand(
            label=DURABLE_SYNC_COPY['cancel'],
            command=format_cli_command(
                python_exe, batch_script_path, ['sync-cancel', '<RUN>']
            ),
        ),
        DiagnosticsCommand(
            label=DURABLE_SYNC_RUN_COPY['derive_preview_command'],
            command=format_cli_command(
                python_exe, batch_script_path,
                ['sync-derive', '<RUN>', '--preview', '--output', 'json'],
            ),
        ),
        DiagnosticsCommand(
            label=DURABLE_SYNC_RUN_COPY['derive_exclusion_preview_command'],
            command=format_cli_command(
                python_exe, batch_script_path,
                ['sync-derive', '<RUN>', '--preview', '--exclude-unknown', '--output', 'json'],
            ),
        ),
        DiagnosticsCommand(
            label=DURABLE_SYNC_COPY['derive'],
            command=format_cli_command(
                python_exe, batch_script_path,
                ['sync-derive', '<RUN>', '--run-id-file', '<NEW_JSON_FILE>'],
            ),
        ),
        DiagnosticsCommand(
            label=DURABLE_SYNC_RUN_COPY['derive_model_change_command'],
            command=format_cli_command(
                python_exe, batch_script_path,
                ['sync-derive', '<RUN>', '--profile', '<PROFILE_ID>', '--reuse-accepted-on-model-change', '--run-id-file', '<NEW_JSON_FILE>'],
            ),
        ),
        DiagnosticsCommand(
            label=DURABLE_SYNC_RUN_COPY['rag_check_command'],
            command=format_cli_command(
                python_exe, batch_script_path, ['check', '<RUN>']
            ),
        ),
        DiagnosticsCommand(
            label=DURABLE_SYNC_RUN_COPY['rag_apply_command'],
            command=format_cli_command(
                python_exe, batch_script_path, ['apply', '<RUN>']
            ),
        ),
        DiagnosticsCommand(
            label=DURABLE_SYNC_RUN_COPY['rag_retry_command'],
            command=format_cli_command(
                python_exe, batch_script_path,
                ['apply', '<RUN>', '--retry-unknown-rag', '<CONFIRMATION_TOKEN>'],
            ),
        ),
        *(
            DiagnosticsCommand(
                label=VERSION_ASSET_COPY[label],
                command=format_cli_command(python_exe, batch_script_path, args),
            )
            for label, args in (
                ("export_snapshot", ["export-project-snapshot", "--version-id", "<GAME_VERSION>"]),
                ("export_snapshot_diagnostics", [
                    "export-project-snapshot", "--version-id", "<GAME_VERSION>",
                    "--output", "json", "--strict-exit-codes",
                ]),
                ("reconcile_snapshots", [
                    "reconcile-project-snapshots",
                    "path/to/base/project_snapshot.json",
                    "path/to/target/project_snapshot.json",
                ]),
                ("build_translation_records", [
                    "build-translation-records",
                    "path/to/base/project_snapshot.json",
                    "path/to/batch/manifest.json",
                ]),
                ("build_reuse_candidates", [
                    "build-reuse-candidates",
                    "path/to/base/project_snapshot.json",
                    "path/to/target/project_snapshot.json",
                    "path/to/reconciliation/reconciliation_report.json",
                    "path/to/records/translation_records.json",
                ]),
                ("import_reuse_decisions", [
                    "import-reuse-decisions",
                    "path/to/reuse/reuse_report.json",
                    "path/to/reuse_decisions.jsonl",
                ]),
                ("export_reuse_results", [
                    "export-reuse-results",
                    "path/to/reuse/reuse_report.json",
                    "path/to/target/batch/manifest.json",
                ]),
            )
            if engine_supports_operation(engine, args[0])
        ),
        DiagnosticsCommand(
            label="项目分析状态",
            command=format_cli_command(
                python_exe,
                batch_script_path,
                ["project-analysis-status"],
            ),
        ),
        DiagnosticsCommand(
            label="项目分析·导入关键词摘要",
            command=format_cli_command(
                python_exe,
                batch_script_path,
                [
                    "project-analysis-ingest-keywords",
                    "--summary-jsonl",
                    "path/to/keyword_chunk_summaries.jsonl",
                ],
            ),
        ),
        DiagnosticsCommand(
            label="项目分析·构建结构草稿",
            command=format_cli_command(
                python_exe,
                batch_script_path,
                ["project-analysis-build-structure"],
            ),
        ),
        DiagnosticsCommand(
            label=PROJECT_ANALYSIS_COPY["generate_command"],
            command=format_cli_command(
                python_exe,
                batch_script_path,
                ["project-analysis-generate"],
            ),
        ),
        DiagnosticsCommand(
            label=REVIEW_RETRY_COPY["analysis_command"],
            command=format_cli_command(
                python_exe, batch_script_path,
                ["project-analysis-generate", "--retry-unknown", "<CONFIRMATION_TOKEN>"],
            ),
        ),
        DiagnosticsCommand(
            label="项目分析·发布 brief",
            command=format_cli_command(
                python_exe,
                batch_script_path,
                ["project-analysis-publish"],
            ),
        ),
        DiagnosticsCommand(
            label="项目分析·撤销发布",
            command=format_cli_command(
                python_exe,
                batch_script_path,
                ["project-analysis-unpublish"],
            ),
        ),
        DiagnosticsCommand(
            label="最终审校·构建 campaign",
            command=format_cli_command(
                python_exe,
                batch_script_path,
                ["final-review-build"],
            ),
        ),
        DiagnosticsCommand(
            label="最终审校·状态",
            command=format_cli_command(
                python_exe,
                batch_script_path,
                ["final-review-status", manifest_path],
            ),
        ),
        DiagnosticsCommand(
            label="最终审校·导出 findings",
            command=format_cli_command(
                python_exe,
                batch_script_path,
                ["final-review-export", manifest_path],
            ),
        ),
        DiagnosticsCommand(
            label="最终审校·续跑 requests",
            command=format_cli_command(
                python_exe,
                batch_script_path,
                ["final-review-resume", manifest_path],
            ),
        ),
        DiagnosticsCommand(
            label="最终审校·摄入结果",
            command=format_cli_command(
                python_exe,
                batch_script_path,
                ["final-review-ingest-results", manifest_path],
            ),
        ),
        ]
    )
    # Keep usage commands ahead of mode-specific early returns so revision /
    # keyword / retry packages expose the same import/report actions.
    commands.extend(
        [
            DiagnosticsCommand(
                label=QUALITY_REPORT_EXPORT_LABEL,
                command=format_cli_command(
                    python_exe,
                    batch_script_path,
                    ["quality-report", manifest_path],
                ),
            ),
            DiagnosticsCommand(
                label="导入当前结果用量",
                command=format_cli_command(
                    python_exe,
                    batch_script_path,
                    ["usage-import", manifest_path],
                ),
            ),
            DiagnosticsCommand(
                label="查看项目模型用量",
                command=format_cli_command(
                    python_exe, batch_script_path, ["usage-report"]
                ),
            ),
        ]
    )

    mode = manifest.get("mode")
    mode_text = mode.strip() if isinstance(mode, str) else ""
    if mode_text == "final_review":
        execution_strategy = str(
            manifest.get("execution_strategy") or "gemini_batch"
        )
        if execution_strategy == "sync":
            commands.extend(
                [
                    DiagnosticsCommand(
                        label="最终审校状态（当前包）",
                        command=format_cli_command(
                            python_exe,
                            batch_script_path,
                            ["final-review-status", manifest_path],
                        ),
                    ),
                    DiagnosticsCommand(
                        label=FINAL_REVIEW_SYNC_COMMAND_LABEL,
                        command=format_cli_command(
                            python_exe,
                            batch_script_path,
                            ["final-review-run-sync", manifest_path],
                        ),
                    ),
                    DiagnosticsCommand(
                        label=REVIEW_RETRY_COPY["review_command"],
                        command=format_cli_command(
                            python_exe, batch_script_path,
                            ["final-review-run-sync", manifest_path, "--retry-unknown", "<CONFIRMATION_TOKEN>"],
                        ),
                    ),
                    DiagnosticsCommand(
                        label="导出最终审校报告",
                        command=format_cli_command(
                            python_exe,
                            batch_script_path,
                            ["final-review-export", manifest_path],
                        ),
                    ),
                ]
            )
            commands.append(
                DiagnosticsCommand(
                    label="把已选 findings 生成订正预览",
                    command=format_cli_command(
                        python_exe,
                        batch_script_path,
                        ["final-review-create-revisions", manifest_path],
                    ),
                )
            )
        else:
            commands.extend(
                [
                    DiagnosticsCommand(
                        label="最终审校状态（当前包）",
                        command=format_cli_command(
                            python_exe,
                            batch_script_path,
                            ["final-review-status", manifest_path],
                        ),
                    ),
                    DiagnosticsCommand(
                        label="导出最终审校报告",
                        command=format_cli_command(
                            python_exe,
                            batch_script_path,
                            ["final-review-export", manifest_path],
                        ),
                    ),
                    DiagnosticsCommand(
                        label="续跑最终审校 requests",
                        command=format_cli_command(
                            python_exe,
                            batch_script_path,
                            ["final-review-resume", manifest_path],
                        ),
                    ),
                    DiagnosticsCommand(
                        label="摄入最终审校结果",
                        command=format_cli_command(
                            python_exe,
                            batch_script_path,
                            ["final-review-ingest-results", manifest_path],
                        ),
                    ),
                ]
            )
            commands.append(
                DiagnosticsCommand(
                    label="把已选 findings 生成订正预览",
                    command=format_cli_command(
                        python_exe,
                        batch_script_path,
                        ["final-review-create-revisions", manifest_path],
                    ),
                )
            )
            commands.extend(
                build_cloud_job_commands(
                    python_exe=python_exe,
                    batch_script_path=batch_script_path,
                    manifest_path=manifest_path,
                    manifest=manifest,
                    submit_max_cost=submit_max_cost,
                    submit_label="提交最终审校任务",
                    status_label="查询最终审校状态",
                    download_label="下载最终审校结果",
                )
            )
    if mode_text == "revision":
        proposal_import = manifest.get("proposal_import")
        proposal_path = str(
            (
                proposal_import.get("proposal_path")
                if isinstance(proposal_import, dict)
                else ""
            )
            or ""
        ).strip()
        if proposal_path:
            proposal_args = ["import-revision-proposals", proposal_path]
            corpus_manifest_path = str(
                (
                    proposal_import.get("corpus_manifest_path")
                    if isinstance(proposal_import, dict)
                    else ""
                )
                or ""
            ).strip()
            if corpus_manifest_path:
                proposal_args.extend(
                    ["--corpus-manifest", corpus_manifest_path]
                )
            commands.append(
                DiagnosticsCommand(
                    label="导入结构化润色提案",
                    command=format_cli_command(
                        python_exe,
                        batch_script_path,
                        proposal_args,
                    ),
                )
            )
            staged_selection_path = str(
                (
                    proposal_import.get("staged_selection_path")
                    if isinstance(proposal_import, dict)
                    else ""
                )
                or ""
            ).strip()
            selection_path = str(
                (
                    proposal_import.get("selection_path")
                    if isinstance(proposal_import, dict)
                    else ""
                )
                or ""
            ).strip()
            if staged_selection_path and selection_path:
                commands.append(
                    DiagnosticsCommand(
                        label="确认润色候选并生成预览",
                        command=format_cli_command(
                            python_exe,
                            batch_script_path,
                            [
                                "confirm-revision-proposals",
                                staged_selection_path,
                                "--selection-file",
                                selection_path,
                            ],
                        ),
                    )
                )
        if manifest.get("execution") == "sync":
            if manifest.get("revision_checkpoint_version") == 1 and not manifest.get("revision_applied_at"):
                resume_args = ["sync-revisions", "--resume", manifest_path]
                for label, args in (
                    (SYNC_REVISION_COPY['command'], resume_args),
                    (SYNC_REVISION_COPY['retry_command'], [*resume_args, "--retry-unknown"]),
                ):
                    commands.append(DiagnosticsCommand(
                        label=label, command=format_cli_command(python_exe, batch_script_path, args),
                    ))
        elif not manifest.get("submit_disabled"):
            commands.extend(
                build_cloud_job_commands(
                    python_exe=python_exe,
                    batch_script_path=batch_script_path,
                    manifest_path=manifest_path,
                    manifest=manifest,
                    submit_max_cost=submit_max_cost,
                    submit_label="提交订正任务",
                    status_label="查询订正状态",
                    download_label="下载订正结果",
                )
            )
        commands.append(
            DiagnosticsCommand(
                label="预览订正结果",
                command=format_cli_command(
                    python_exe,
                    batch_script_path,
                    ["preview-revisions", manifest_path],
                ),
            )
        )
        if not manifest.get("revision_applied_at"):
            commands.append(
                DiagnosticsCommand(
                    label="写回订正（预览确认后）",
                    command=format_cli_command(
                        python_exe,
                        batch_script_path,
                        ["apply-revisions", manifest_path],
                    ),
                )
            )
        return commands

    if mode_text == "keyword_extraction":
        commands.extend(
            build_cloud_job_commands(
                python_exe=python_exe,
                batch_script_path=batch_script_path,
                manifest_path=manifest_path,
                manifest=manifest,
                submit_max_cost=submit_max_cost,
                submit_label="提交关键词任务",
                status_label="查询关键词状态",
                download_label="下载关键词结果",
            )
        )
        commands.append(
            DiagnosticsCommand(
                label="导出关键词报告",
                command=format_cli_command(
                    python_exe,
                    batch_script_path,
                    ["export-keywords", manifest_path],
                ),
            )
        )
        commands.append(
            DiagnosticsCommand(
                label="离线复核关键词证据（只读）",
                command=format_cli_command(
                    python_exe,
                    batch_script_path,
                    ["review-keywords", manifest_path],
                ),
            )
        )
        keyword_export = manifest.get("keyword_export")
        if isinstance(keyword_export, dict):
            jsonl_path = keyword_export.get("jsonl_path")
            if isinstance(jsonl_path, str) and jsonl_path.strip():
                commands.append(
                    DiagnosticsCommand(
                        label="合并候选到 glossary（预览）",
                        command=format_cli_command(
                            python_exe,
                            batch_script_path,
                            build_merge_keywords_cli_command(
                                manifest_path,
                                dry_run=True,
                            ),
                        ),
                    )
                )
                commands.append(
                    DiagnosticsCommand(
                        label="合并候选到 glossary",
                        command=format_cli_command(
                            python_exe,
                            batch_script_path,
                            build_merge_keywords_cli_command(manifest_path),
                        ),
                    )
                )
        return commands

    commands.append(DiagnosticsCommand(
        label=BATCH_CHECK_WORKFLOW_COPY["local_status_command"],
        command=format_cli_command(
            python_exe, batch_script_path, ["status", manifest_path, "--local", "--output", "json"],
        ),
    ))
    retry_parent = manifest.get("retry_of_manifest")
    if isinstance(retry_parent, str) and retry_parent.strip():
        parent_manifest_path = retry_parent.strip()
        commands.extend(
            build_cloud_job_commands(
                python_exe=python_exe,
                batch_script_path=batch_script_path,
                manifest_path=manifest_path,
                manifest=manifest,
                submit_max_cost=submit_max_cost,
                submit_label="提交补译任务",
                status_label="查询补译状态",
                download_label="下载补译结果",
            )
        )
        commands.extend(
            [
                DiagnosticsCommand(
                    label=BATCH_CHECK_WORKFLOW_COPY["check_retry_command"],
                    command=format_cli_command(
                        python_exe, batch_script_path, ["check", manifest_path, "--output", "json"],
                    ),
                ),
                DiagnosticsCommand(
                    label="合并补译结果",
                    command=format_cli_command(
                        python_exe,
                        batch_script_path,
                        ["merge-retry", parent_manifest_path, manifest_path, "--require-checked-retry"],
                    ),
                ),
                DiagnosticsCommand(
                    label="重新检查父任务",
                    command=format_cli_command(
                        python_exe,
                        batch_script_path,
                        ["check", parent_manifest_path],
                    ),
                ),
            ]
        )
        return commands

    commands.extend(
        build_cloud_job_commands(
            python_exe=python_exe,
            batch_script_path=batch_script_path,
            manifest_path=manifest_path,
            manifest=manifest,
            submit_max_cost=submit_max_cost,
        )
    )
    commands.append(
        DiagnosticsCommand(
            label="估算提交成本",
            command=format_cli_command(
                python_exe,
                batch_script_path,
                ["estimate-cost", manifest_path],
            ),
        )
    )
    commands.append(
        DiagnosticsCommand(
            label="检查翻译结果",
            command=format_cli_command(
                python_exe,
                batch_script_path,
                ["check", manifest_path],
            ),
        )
    )
    from gui_qt.reports.ab_experiment_report import (
        build_compare_variants_cli_args,
        translation_ab_engine_supported,
    )

    if translation_ab_engine_supported(engine, manifest):
        commands.append(
            DiagnosticsCommand(
                label="翻译 A/B 对比（试跑）",
                command=format_cli_command(
                    python_exe,
                    batch_script_path,
                    build_compare_variants_cli_args(
                        manifest_path,
                        "<variants.json>",
                        dry_run=True,
                    ),
                ),
            )
        )

    safety_level = manifest_check_safety_level(manifest)
    if not manifest.get("applied_at") and safety_level == "safe":
        commands.append(
            DiagnosticsCommand(
                label="写回翻译（仅可写回）",
                command=format_cli_command(
                    python_exe,
                    batch_script_path,
                    ["apply", manifest_path],
                ),
            )
        )
        if engine != 'rpgmaker_mv':
            for label, option in (('导出翻译文件（CLI，仅导出）', '--export-only'),
                                  ('写回并导出翻译文件（CLI）', '--export-dir')):
                commands.append(DiagnosticsCommand(label=label, command=format_cli_command(
                    python_exe, batch_script_path, ['apply', manifest_path, option, '<EXPORT_ROOT>'])))

    if safety_level == "warn":
        commands.extend(
            build_warn_remediation_commands(
                python_exe=python_exe,
                batch_script_path=batch_script_path,
                manifest_path=manifest_path,
                manifest=manifest,
                submit_max_cost=submit_max_cost,
            )
        )

    commands.extend(
        build_split_child_submit_commands(
            python_exe=python_exe,
            batch_script_path=batch_script_path,
            manifest=manifest,
            submit_max_cost=submit_max_cost,
        )
    )

    return commands


def build_split_child_submit_commands(
    *,
    python_exe: str,
    batch_script_path: str,
    manifest: dict[str, object],
    submit_max_cost: float | None = None,
) -> list[DiagnosticsCommand]:
    children = manifest.get("split_children")
    if not isinstance(children, list):
        return []

    commands: list[DiagnosticsCommand] = []
    for index, child_path in enumerate(children, start=1):
        if not isinstance(child_path, str) or not child_path.strip():
            continue
        commands.append(
            DiagnosticsCommand(
                label=f"提交拆分包 {index:02d}",
                command=format_cli_command(
                    python_exe,
                    batch_script_path,
                    build_submit_cli_args(child_path.strip(), submit_max_cost),
                ),
            )
        )
    return commands


def build_cloud_job_commands(
    *,
    python_exe: str,
    batch_script_path: str,
    manifest_path: str,
    manifest: dict[str, object],
    submit_max_cost: float | None = None,
    submit_label: str = "提交批量任务",
    status_label: str = "查询任务状态",
    download_label: str = "下载翻译结果",
) -> list[DiagnosticsCommand]:
    commands: list[DiagnosticsCommand] = []
    if not manifest.get("job_name"):
        uncertain_kind = get_uncertain_submit_kind(manifest_path)
        if uncertain_kind == "job_created_uncommitted":
            commands.append(
                DiagnosticsCommand(
                    label="恢复提交状态",
                    command=format_cli_command(
                        python_exe,
                        batch_script_path,
                        build_recover_submit_cli_args(manifest_path),
                    ),
                )
            )
        commands.append(
            DiagnosticsCommand(
                label=submit_label,
                command=format_cli_command(
                    python_exe,
                    batch_script_path,
                    build_submit_cli_args(manifest_path, submit_max_cost),
                ),
            )
        )

    commands.extend(
        [
            DiagnosticsCommand(
                label=status_label,
                command=format_cli_command(
                    python_exe,
                    batch_script_path,
                    ["status", manifest_path],
                ),
            ),
            DiagnosticsCommand(
                label=download_label,
                command=format_cli_command(
                    python_exe,
                    batch_script_path,
                    ["download", manifest_path],
                ),
            ),
        ]
    )
    return commands


def manifest_check_safety_level(manifest: dict[str, object]) -> str:
    summary = manifest.get("last_check_summary")
    if not isinstance(summary, dict):
        return ""
    writeback_gate = summary.get("writeback_gate")
    if isinstance(writeback_gate, dict):
        if writeback_gate.get("decision") == "allow":
            return "safe"
        safety = summary.get("safety_level")
        return "warn" if isinstance(safety, str) and safety.strip().lower() == "warn" else "block"
    # Contract v3 check summaries always carry a writeback gate.  Legacy
    # summaries are stale for apply; keep warn/block visible for remediation
    # but never infer "safe" from the old field alone.
    safety = summary.get("safety_level")
    safety_text = safety.strip().lower() if isinstance(safety, str) else ""
    return safety_text if safety_text in {"warn", "block"} else ""


def existing_retry_manifest_path(manifest: dict[str, object]) -> str:
    retry_path = manifest.get("last_retry_manifest_path")
    if isinstance(retry_path, str) and retry_path.strip():
        return retry_path.strip()
    return ""


def build_warn_remediation_commands(
    *,
    python_exe: str,
    batch_script_path: str,
    manifest_path: str,
    manifest: dict[str, object],
    submit_max_cost: float | None = None,
) -> list[DiagnosticsCommand]:
    existing_retry_path = existing_retry_manifest_path(manifest)
    retry_manifest_path = existing_retry_path or "RETRY_MANIFEST_PATH"

    commands: list[DiagnosticsCommand] = []
    if not existing_retry_path:
        commands.append(
            DiagnosticsCommand(
                label="生成补译包",
                command=format_cli_command(
                    python_exe,
                    batch_script_path,
                    ["build-retry", manifest_path],
                ),
            )
        )

    commands.extend(
        [
        DiagnosticsCommand(
            label="提交补译任务",
            command=format_cli_command(
                python_exe,
                batch_script_path,
                build_submit_cli_args(retry_manifest_path, submit_max_cost),
            ),
        ),
        DiagnosticsCommand(
            label="查询补译状态",
            command=format_cli_command(
                python_exe,
                batch_script_path,
                ["status", retry_manifest_path],
            ),
        ),
        DiagnosticsCommand(
            label="下载补译结果",
            command=format_cli_command(
                python_exe,
                batch_script_path,
                ["download", retry_manifest_path],
            ),
        ),
        DiagnosticsCommand(
            label=BATCH_CHECK_WORKFLOW_COPY["check_retry_command"],
            command=format_cli_command(
                python_exe, batch_script_path, ["check", retry_manifest_path, "--output", "json"],
            ),
        ),
        DiagnosticsCommand(
            label="合并补译结果",
            command=format_cli_command(
                python_exe,
                batch_script_path,
                ["merge-retry", manifest_path, retry_manifest_path, "--require-checked-retry"],
            ),
        ),
        DiagnosticsCommand(
            label="重新检查翻译结果",
            command=format_cli_command(
                python_exe,
                batch_script_path,
                ["check", manifest_path],
            ),
        ),
        ]
    )
    return commands


def build_manifest_facts(manifest: dict[str, object], manifest_path: str) -> list[str]:
    facts: list[str] = []
    if manifest_path:
        facts.append(format_manifest_path_fact(manifest_path))

    package_dir = resolve_package_dir(manifest_path, manifest)
    if package_dir:
        facts.append(format_package_dir_fact(package_dir))

    job_name = manifest.get("job_name")
    if isinstance(job_name, str) and job_name.strip():
        facts.append(format_job_fact(job_name.strip()))
    else:
        facts.append("云端任务：尚未提交")

    job_state = manifest.get("job_state")
    if isinstance(job_state, str) and job_state.strip():
        facts.append(format_job_state_fact(job_state.strip()))

    last_summary = manifest.get("last_check_summary")
    if isinstance(last_summary, dict):
        safety = last_summary.get("safety_level")
        if isinstance(safety, str) and safety.strip():
            facts.append(format_safety_fact(safety.strip(), prefix="最近检查"))

    applied_at = manifest.get("applied_at")
    if isinstance(applied_at, str) and applied_at.strip():
        facts.append(f"已写回：{applied_at.strip()}")

    display_name = manifest.get("display_name")
    if isinstance(display_name, str) and display_name.strip():
        facts.append(f"显示名称：{display_name.strip()}")

    cost_estimate = manifest.get("cost_estimate")
    if isinstance(cost_estimate, dict):
        facts.extend(format_cost_estimate_facts(cost_estimate))

    if manifest_path and not (isinstance(job_name, str) and job_name.strip()):
        facts.extend(load_uncertain_submit_facts_from_manifest(manifest_path))

    non_chinese_rules = manifest.get("non_chinese_rules")
    if isinstance(non_chinese_rules, dict):
        for fact in format_non_chinese_rules_facts(non_chinese_rules):
            facts.append(f"非中文校验：{fact}")

    mode = manifest.get("mode")
    if isinstance(mode, str) and mode.strip():
        facts.append(f"任务类型：{manifest_mode_label(mode.strip())}")

    facts.extend(format_translation_plan_facts(manifest))

    return facts


def format_translation_plan_facts(manifest: dict[str, object]) -> list[str]:
    """Render a compact, credential-free plan/request diagnostics summary."""
    plan = manifest.get("translation_plan")
    if not isinstance(plan, dict) or not plan:
        return [TRANSLATION_PLAN_COPY["legacy"]]
    facts = [TRANSLATION_PLAN_COPY["current"]]
    fingerprint = str(plan.get("plan_fingerprint") or "")
    if fingerprint:
        facts.append(f'{TRANSLATION_PLAN_COPY["fingerprint"]}：{fingerprint}')
    summaries = list(plan.get("request_summaries") or [])
    diagnostics = manifest.get("translation_plan_diagnostics")
    if not isinstance(diagnostics, dict):
        diagnostics = {}
    derived_diagnostics = translation_plan.summarize_request_diagnostics(summaries)
    facts.append(
        f'{TRANSLATION_PLAN_COPY["requests"]}：'
        f'{int(diagnostics.get("request_count", derived_diagnostics["request_count"]))}'
    )
    truncated = int(
        diagnostics.get(
            "context_truncated_requests",
            derived_diagnostics["context_truncated_requests"],
        )
    )
    dropped = int(
        diagnostics.get(
            "context_dropped_entries",
            derived_diagnostics["context_dropped_entries"],
        )
    )
    if truncated:
        facts.append(f'{TRANSLATION_PLAN_COPY["context_truncated"]}：{truncated}')
    if dropped:
        facts.append(f'{TRANSLATION_PLAN_COPY["context_dropped"]}：{dropped}')
    provider_downgrades = int(
        diagnostics.get(
            "context_provider_downgrade_count",
            derived_diagnostics["context_provider_downgrade_count"],
        )
    )
    if provider_downgrades:
        facts.append(
            f'{TRANSLATION_PLAN_COPY["context_provider_downgrade"]}：'
            f'{provider_downgrades}'
        )
    return facts


def _project_usage_facts(game_root: str | None) -> list[str]:
    if not game_root:
        return []
    try:
        return format_usage_ledger_facts(model_usage_ledger.query_usage(game_root))
    except (OSError, ValueError, model_usage_ledger.UsageLedgerError):
        return [format_notice_fact(USAGE_LEDGER_COPY["load_error"])]


def _usage_report_command(
    batch_script_path: str,
    python_exe: str,
) -> list[DiagnosticsCommand]:
    if not batch_script_path:
        return []
    return [
        DiagnosticsCommand(
            label="查看项目模型用量",
            command=format_cli_command(
                python_exe, batch_script_path, ["usage-report"]
            ),
        )
    ]


def _mv_pause_commands():
    return [
        (DURABLE_SYNC_RUN_COPY['pause'], ['sync-pause', '<RUN>']),
        (DURABLE_SYNC_RUN_COPY['resume_limits'], [
            'sync-resume', '<RUN>', '--max-in-flight', '<N>', '--max-total-attempts', '<N>',
            '--max-elapsed-seconds', '<SECONDS>', '--pause-generation', '<GENERATION>',
        ]),
    ]


def mv_cli_commands(
    python_exe: str,
    batch_script_path: str,
    *,
    manifest_path: str = '',
    manifest: dict[str, object] | None = None,
) -> list[DiagnosticsCommand]:
    """Only advertise the actual MV product routes."""
    kw_manifest = (
        manifest_path
        if manifest_path and isinstance(manifest, dict) and manifest.get('mode') == 'keyword_extraction'
        else '<MANIFEST>'
    )
    commands = [
        ('MV 自动识别与项目准备检查', ['doctor']),
        ('MV 兼容性只读调查', ['mv-compatibility', '--output', 'json']),
        ('导出 MV 兼容性待审阅清单', ['mv-compatibility', '--export-dir', '<OUTPUT_DIR>', '--output', 'json']),
        ('MV 覆盖与重复事件复用计数', ['coverage-status', '--output', 'json']),
        ('MV 启动预检', ['translate-preflight', '--strategy', 'sync']),
        ('MV 补译派生预检（检索前暂估复用，检索后确认）', ['translate-preflight', '--strategy', 'sync', '--derive-from', '<RUN>']),
        ('MV Batch 启动预检', ['translate-preflight', '--strategy', 'gemini_batch']),
        ('MV 构建 Batch 翻译任务', ['build', '--skip-prepare']),
        ('导出覆盖材料', ['coverage-status', '--export-dir', '<OUTPUT_DIR>']),
        ('导入覆盖审阅', ['coverage-review-import', '--file', '<REVIEW.json>']),
        ('预览审定术语合并', ['merge-keywords-to-glossary', '<CANDIDATES.jsonl>', '--dry-run', '--yes']),
        ('MV 同步关键词与概要', ['sync-keywords']),
        ('继续 MV 同步关键词（复用有效成果，仅补缺失、失败与不完整块）', ['sync-keywords', '--resume', kw_manifest]),
        ('确认重试结果未知的关键词请求', ['sync-keywords', '--resume', kw_manifest, '--retry-unknown']),
        ('导出 MV 关键词报告', ['export-keywords', kw_manifest]),
        ('离线复核关键词证据（只读）', ['review-keywords', kw_manifest]),
        ('离线复核并另存关键词报告（只读）', ['review-keywords', kw_manifest, '--output-dir', '<OUTPUT_DIR>']),
        (BOOTSTRAP_PROGRESS_COPY['source_command'], ['bootstrap-source-index', '--skip-prepare', '--output', 'json']),
        (BOOTSTRAP_PROGRESS_COPY['mv_source_index_retry_command'], [
            'bootstrap-source-index', '--strategy', '<sync|gemini_batch>', '--retry-unknown-source-index',
            '<CONFIRMATION_TOKEN>', '--output', 'json',
        ]),
        (BOOTSTRAP_PROGRESS_COPY['history_command'], ['bootstrap-rag', '--skip-prepare', '--output', 'json']),
        (BOOTSTRAP_PROGRESS_COPY['mv_history_retry_command'], [
            'bootstrap-rag', '--strategy', '<sync|gemini_batch>', '--retry-unknown-rag',
            '<CONFIRMATION_TOKEN>', '--output', 'json',
        ]),
        ('MV Batch 预建原文索引', ['bootstrap-source-index', '--strategy', 'gemini_batch', '--output', 'json']),
        ('MV Batch 预建已审阅历史', ['bootstrap-rag', '--strategy', 'gemini_batch', '--output', 'json']),
    ]
    for name in ('submit', 'status', 'download', 'check', 'apply', 'build-retry'):
        commands.append((f'MV Batch · {name}', [name, '<MANIFEST>']))
    commands.append(('MV Batch · 合并补译', [
        'merge-retry', '<PARENT_MANIFEST>', '<RETRY_MANIFEST>', '--require-checked-retry',
    ]))
    commands.append((DURABLE_SYNC_RUN_COPY['query_retry_command'], [
        'sync-start', '--retry-unknown-embedding', '<CONFIRMATION_TOKEN>',
    ]))
    commands.append((DURABLE_SYNC_RUN_COPY['query_fresh_start_command'], [
        'sync-start', '--client-token', '<NEW_TOKEN>',
    ]))
    commands.append(('同步翻译·按当前预算上限分段启动（不自动扩限）', [
        'sync-start', '--allow-segmented-run', '--output', 'json',
    ]))
    commands.append((DURABLE_SYNC_RUN_COPY['derive_preview_command'], [
        'sync-derive', '<RUN>', '--preview', '--output', 'json',
    ]))
    commands.append((DURABLE_SYNC_RUN_COPY['derive_exclusion_preview_command'], [
        'sync-derive', '<RUN>', '--preview', '--exclude-unknown', '--output', 'json',
    ]))
    commands.append((DURABLE_SYNC_RUN_COPY['derive_model_change_command'], [
        'sync-derive', '<RUN>', '--profile', '<PROFILE_ID>', '--reuse-accepted-on-model-change', '--run-id-file', '<NEW_JSON_FILE>',
    ]))
    commands.extend(_mv_pause_commands())
    for name in ('sync-start', 'sync-status', 'sync-resume', 'sync-cancel', 'sync-derive', 'check', 'apply'):
        args = [name, *(['--latest'] if name == 'sync-status' else ([] if name == 'sync-start' else ['<RUN>']))]
        label_key = 'resume_frozen' if name == 'sync-resume' else name.removeprefix('sync-')
        commands.append((DURABLE_SYNC_COPY.get(label_key, name), args))
    return _doctor_commands(python_exe, batch_script_path) + _sync_quality_commands(python_exe, batch_script_path) + [
            DiagnosticsCommand(label=label, command=format_cli_command(python_exe, batch_script_path, args))
            for label, args in commands] + model_catalog_commands(
                python_exe=python_exe, script_path=batch_script_path,
            )


def sugarcube_cli_commands(python_exe: str, batch_script_path: str) -> list[DiagnosticsCommand]:
    """Show the commands that consume and produce SugarCube HTML artifacts."""
    commands = [
        ('SugarCube 项目检查', ['doctor']),
        (SUGARCUBE_PROJECT_COPY['wiki_literals_export_command'], ['coverage-status', '--export-dir', '<OUTPUT_DIR>']),
        ('导入覆盖审阅', ['coverage-review-import', '--file', '<REVIEW.json>']),
        ('离线预筛 SugarCube 术语', ['sugarcube-keywords', '--candidates-jsonl', '<NEW_CANDIDATES.jsonl>']),
        ('导出 SugarCube 图鉴/词典术语', ['sugarcube-keywords', '--codex-only', '--candidates-jsonl', '<NEW_CANDIDATES.jsonl>']),
        ('离线草拟 SugarCube 宏设定', ['sugarcube-macro-draft']),
        ('预览宏设定差异与预算', ['sugarcube-macro-preview']),
        ('发布已审阅的宏设定', ['sugarcube-macro-publish', '--review-sha256', '<RECEIPT>']),
        (SUGARCUBE_PROJECT_COPY['preflight_command'], ['translate-preflight', '--strategy', 'sync']),
        (SUGARCUBE_PROJECT_COPY['batch_preflight_command'], ['translate-preflight', '--strategy', 'gemini_batch']),
        (SUGARCUBE_PROJECT_COPY['batch_build_command'], ['sugarcube-batch-build', '--output-dir', '<NEW_DIR>']),
        (SUGARCUBE_PROJECT_COPY['batch_verify_command'], ['sugarcube-batch-verify', '<MANIFEST>']),
        ('提交第 N 包', ['submit', '<MANIFEST>', '--part', '<N>']),
        ('续提已上传的第 N 包', ['submit', '<MANIFEST>', '--part', '<N>', '--resume']),
        ('恢复第 N 包的回执', ['recover-submit', '<MANIFEST>', '--part', '<N>']),
        ('查看父任务本地状态', ['status', '<MANIFEST>', '--local']),
        ('刷新第 N 包的远端状态', ['status', '<MANIFEST>', '--part', '<N>']),
        ('下载并校验第 N 包', ['download', '<MANIFEST>', '--part', '<N>']),
        ('回收父任务已提交分包', ['sugarcube-batch-collect', '<PARENT_MANIFEST>']),
        ('为父任务缺口创建小 Batch', ['sugarcube-batch-retry', '<PARENT_MANIFEST>']),
        ('启动或继续父任务 Sync 补译', ['sugarcube-batch-sync', '<PARENT_MANIFEST>']),
        (SUGARCUBE_PROJECT_COPY['batch_check_command'], ['check', '<MANIFEST>']),
        ('写出 Batch 译版 HTML', ['apply', '<MANIFEST>']),
        ('SugarCube 同步翻译', ['sync-start']),
        (SUGARCUBE_PROJECT_COPY['resume_command'], ['sync-resume', '<RUN>']),
        (DURABLE_SYNC_RUN_COPY['derive_preview_command'], ['sync-derive', '<RUN>', '--preview', '--output', 'json']),
        (DURABLE_SYNC_RUN_COPY['derive_exclusion_preview_command'], [
            'sync-derive', '<RUN>', '--preview', '--exclude-unknown', '--output', 'json',
        ]),
        (SUGARCUBE_PROJECT_COPY['derive_command'], ['sync-derive', '<RUN>']),
        (SUGARCUBE_PROJECT_COPY['sync_check_command'], ['check', '<RUN>']),
        ('写出 SugarCube 译版 HTML', ['apply', '<RUN>']),
    ]
    return [
        DiagnosticsCommand(label=label, command=format_cli_command(python_exe, batch_script_path, args))
        for label, args in commands
    ]


def idle_diagnostics_context(
    *,
    game_root: str | None = None,
    batch_script_path: str = "",
    python_exe: str = "python",
    engine: str = 'renpy',
) -> DiagnosticsContext:
    commands = list(_usage_report_command(batch_script_path, python_exe))
    commands.extend(_doctor_commands(python_exe, batch_script_path))
    commands.extend(model_catalog_commands(python_exe=python_exe, script_path=batch_script_path))
    preflight = _translate_preflight_command(python_exe, batch_script_path)
    if preflight is not None:
        commands.append(preflight)
    commands.extend(
        model_config_migration_commands(
            python_exe=python_exe, script_path=batch_script_path
        )
    )
    if engine == 'rpgmaker_mv':
        commands = mv_cli_commands(python_exe, batch_script_path)
    elif engine == 'sugarcube':
        commands = sugarcube_cli_commands(python_exe, batch_script_path)
    else:
        commands.extend(_sync_quality_commands(python_exe, batch_script_path))
        commands.extend(_isolated_project_run_commands(python_exe, batch_script_path))
        commands.extend(_queue_management_commands(python_exe, batch_script_path))
    return DiagnosticsContext(
        status="idle",
        heading="暂无任务上下文",
        message=MODEL_CONFIG_MIGRATION_COPY["idle_hint"],
        facts=_project_usage_facts(game_root),
        paths=[],
        commands=commands,
        manifest_json_preview="",
    )


def sync_diagnostics_context(
    *,
    sync_script_path: str,
    batch_script_path: str = "",
    game_root: str | None = None,
    python_exe: str = "python",
    preview_manifest_path: str = "",
    preview_manifest: dict[str, object] | None = None,
    path_exists: Callable[[str], bool] | None = None,
    engine: str = 'renpy',
) -> DiagnosticsContext:
    command = format_cli_command(python_exe, sync_script_path, [])
    commands = [DiagnosticsCommand(label="同步翻译", command=command)]
    commands.extend(_doctor_commands(python_exe, batch_script_path))
    commands.extend(model_catalog_commands(python_exe=python_exe, script_path=batch_script_path))
    commands.extend(_usage_report_command(batch_script_path, python_exe))
    preflight = _translate_preflight_command(python_exe, batch_script_path)
    if preflight is not None:
        commands.append(preflight)
    commands.extend(model_config_migration_commands(
        python_exe=python_exe, script_path=batch_script_path or sync_script_path,
    ))
    facts = _project_usage_facts(game_root)
    paths = []
    preview = ""
    status = "ready"
    message = "同步模式会先生成差异预览；以下为可手动运行的同步命令。"
    if preview_manifest is not None:
        facts.extend(format_translation_plan_facts(preview_manifest))
        package_dir = resolve_package_dir(preview_manifest_path, preview_manifest)
        exists = path_exists or _default_path_exists
        if preview_manifest_path and exists(preview_manifest_path):
            paths.append(DiagnosticsPathEntry("同步预览任务记录", preview_manifest_path))
        report_path = str(preview_manifest.get("report_path") or "")
        if report_path and package_dir:
            report_path = join_directory_file(package_dir, report_path)
            if exists(report_path):
                paths.append(DiagnosticsPathEntry("同步翻译差异预览", report_path))
        preview = format_manifest_json_preview(preview_manifest)
        if not isinstance(preview_manifest.get("translation_plan"), dict):
            status = "warning"
            message = TRANSLATION_PLAN_COPY["legacy"]
    if engine == 'rpgmaker_mv':
        commands = mv_cli_commands(python_exe, batch_script_path)
        message = 'MV 支持 Gemini Batch 与耐久 Sync；原生验收仍单列。'
    elif engine == 'sugarcube':
        commands = sugarcube_cli_commands(python_exe, batch_script_path)
        message = SUGARCUBE_PROJECT_COPY['sync_message']
    else:
        commands.extend(_isolated_project_run_commands(python_exe, batch_script_path))
        commands.extend(_queue_management_commands(python_exe, batch_script_path))
    return DiagnosticsContext(
        status=status,
        heading="同步翻译上下文",
        message=message,
        facts=facts,
        paths=paths,
        commands=commands,
        manifest_json_preview=preview,
    )


def build_diagnostics_context(
    *,
    latest_manifest_path: str | None,
    manifest: dict[str, object] | None,
    batch_script_path: str,
    logs_dir: str,
    python_exe: str = "python",
    path_exists: Callable[[str], bool] | None = None,
    submit_max_cost: float | None = None,
    game_root: str | None = None,
    engine: str = 'renpy',
) -> DiagnosticsContext:
    exists = path_exists or _default_path_exists

    if not latest_manifest_path and not manifest:
        return idle_diagnostics_context(
            engine=engine,
            game_root=game_root,
            batch_script_path=batch_script_path,
            python_exe=python_exe,
        )

    manifest_path = ""
    if manifest:
        stored_path = manifest.get("_manifest_path")
        if isinstance(stored_path, str) and stored_path.strip():
            manifest_path = stored_path.strip()
    if not manifest_path and latest_manifest_path:
        manifest_path = latest_manifest_path

    if not manifest:
        if manifest_path and exists(manifest_path):
            return DiagnosticsContext(
                status="warning",
                heading="无法读取任务记录",
                message="找到了任务记录路径，但内容未能加载。请查看下方原始日志。",
                facts=[
                    format_manifest_path_fact(manifest_path),
                    *_project_usage_facts(game_root),
                ],
                paths=[],
                commands=[],
                manifest_json_preview="",
            )
        return idle_diagnostics_context(
            engine=engine,
            game_root=game_root,
            batch_script_path=batch_script_path,
            python_exe=python_exe,
        )

    package_dir = resolve_package_dir(manifest_path, manifest)
    facts = build_manifest_facts(manifest, manifest_path)

    latest_pointer = join_directory_file(logs_dir, "latest_manifest.txt")
    if exists(latest_pointer):
        facts.append(f"最近任务指针：{latest_pointer}")

    effective_game_root = game_root or str(manifest.get("base_dir") or "")
    facts.extend(_project_usage_facts(effective_game_root))
    paths = collect_existing_report_paths(package_dir, manifest, path_exists=exists)
    commands = build_cli_commands(
        engine=engine,
        python_exe=python_exe,
        batch_script_path=batch_script_path,
        manifest_path=manifest_path,
        manifest=manifest,
        submit_max_cost=submit_max_cost,
    )
    preview = format_manifest_json_preview(manifest)

    status = "ready"
    message = "以下为当前任务记录对应的路径与可手动运行的命令。"
    if manifest_path and latest_manifest_path:
        if _canonical_compare_path(manifest_path) != _canonical_compare_path(
            latest_manifest_path
        ):
            status = "warning"
            message = "当前任务与最近任务记录不一致；下方预览以当前加载的记录为准。"

    return DiagnosticsContext(
        status=status,
        heading="当前任务上下文",
        message=message,
        facts=facts,
        paths=paths,
        commands=commands,
        manifest_json_preview=preview,
    )
