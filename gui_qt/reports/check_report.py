"""User-facing summaries for GUI check/apply commands."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace

from gui_qt.reports.summary_helpers import extend_facts_with_notices
from gui_qt.user_copy import (
    BATCH_CHECK_WORKFLOW_COPY,
    MV_PROJECT_COPY,
    QUALITY_DELIVERY_NOTICE,
    WRITEBACK_INFO_BAR_COPY,
    WRITEBACK_SUMMARY_COPY,
    format_manifest_path_fact,
    format_quality_gate_fact,
    safety_level_label,
)


_HIDDEN_INFO_BAR_STATUSES = frozenset(
    {
        "",
        "idle",
        "running",
        "waiting",
        "applied",
        "exported",
        "applied_and_exported",
        "no-op",
    }
)
_QUALITY_WARNING_FACT_RE = re.compile(r"(\d+)\s*条报警")


@dataclass(frozen=True)
class WritebackInfoBarState:
    """Presentation-only InfoBar model derived from a WritebackSummary."""

    visible: bool
    tone: str = "info"
    title: str = ""
    message: str = ""
    action_label: str = ""
    action_kind: str = ""


@dataclass(frozen=True)
class WritebackSummary:
    """GUI writeback result. Key facts stay in the complete list used by dialogs."""

    status: str
    heading: str
    message: str
    facts: list[str]
    findings: list[str]
    can_apply: bool
    manifest_path: str = ""
    key_facts: tuple[str, ...] = ()


def _impact_facts(check: Mapping[str, object]) -> list[str]:
    reuse = check.get("mv_event_reuse")
    if isinstance(reuse, Mapping) and all(isinstance(reuse.get(k), int) for k in (
        "valid_items", "dispatch_items", "valid_positions", "expected_positions", "reused_positions", "missing_positions"
    )):
        return [MV_PROJECT_COPY["reuse_checked"].format_map(reuse)]
    files = check.get("pending_files")
    lines = check.get("pending_lines")
    if isinstance(files, int) and isinstance(lines, int):
        return [WRITEBACK_SUMMARY_COPY["impact"].format(files=files, lines=lines)]
    return []


def _parse_int_field(output: str, prefix: str) -> int | None:
    match = re.search(rf"^\s*{re.escape(prefix)}\s*(-?\d+)\s*$", output, re.MULTILINE)
    return int(match.group(1)) if match else None


def _parse_line_value(output: str, prefix: str) -> str:
    pattern = re.compile(rf"^\s*{re.escape(prefix)}\s*(.+?)\s*$", re.MULTILINE)
    match = pattern.search(output)
    return match.group(1).strip() if match else ""


def extract_safety_status(output: str) -> str:
    return _parse_line_value(output, "Safety status:")


def extract_check_status(output: str) -> str:
    return _parse_line_value(output, "Check status:") or extract_safety_status(output)


def extract_writeback_gate(output: str) -> str:
    return _parse_line_value(output, "Writeback gate:")


def extract_next_split_manifest(output: str) -> str:
    return _parse_line_value(output, "Next split manifest:")


def parse_check_output(output: str) -> dict[str, object]:
    parsed: dict[str, object] = {
        "safety_status": extract_safety_status(output),
        "findings": [],
    }
    reuse = _parse_line_value(output, "MV event reuse:")
    if reuse:
        try:
            parsed["mv_event_reuse"] = json.loads(reuse)
        except ValueError:
            pass
    for field, key in (
        ("Pending files:", "pending_files"),
        ("Pending lines:", "pending_lines"),
        ("Failure items:", "failure_items"),
        ("Recoverable valid items:", "valid_items"),
        ("Quality warnings:", "quality_warnings"),
        ("Quality blockers:", "quality_blockers"),
        ("Acknowledged warnings:", "acknowledged_warnings"),
    ):
        value = _parse_int_field(output, field)
        if value is not None:
            parsed[key] = value

    report_path = _parse_line_value(output, "Check failure report:")
    if report_path:
        parsed["check_failure_report"] = report_path
    quality_report_path = _parse_line_value(output, "Quality findings report:")
    if quality_report_path:
        parsed["quality_findings_report"] = quality_report_path
    parsed["check_status"] = extract_check_status(output)
    parsed["writeback_gate"] = extract_writeback_gate(output)
    quality_decision = _parse_line_value(output, "Quality gate:")
    if quality_decision:
        parsed["quality_gate_decision"] = quality_decision

    current_section = ""
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line in {"Warn reasons:", "Block reasons:"}:
            current_section = line[:-1].lower().replace(" reasons", "")
            continue
        if current_section and line.startswith("- "):
            parsed.setdefault("findings", []).append(f"[{current_section}] {line[2:].strip()}")
            continue
        if line and not line.startswith("- "):
            current_section = ""

    return parsed


def _can_apply_from_check_fields(
    writeback_gate: object,
    check_status: str,
    safety_status: str,
) -> bool:
    if isinstance(writeback_gate, str) and writeback_gate.strip().lower() == "allow":
        return True
    if isinstance(writeback_gate, str) and writeback_gate.strip().lower() == "deny":
        return False
    # New check output always carries a writeback gate line.  Treat a missing
    # gate as stale rather than inferring allow from the legacy safety label.
    return False


def _can_apply_from_manifest_gate(writeback_gate: object) -> bool:
    if isinstance(writeback_gate, dict):
        return writeback_gate.get("decision") == "allow" and bool(
            writeback_gate.get("can_apply")
        )
    return False


def _format_check_finding(finding: str) -> str:
    if finding.startswith("[warn] "):
        return f"[{safety_level_label('warn')}] {finding[7:]}"
    if finding.startswith("[block] "):
        return f"[{safety_level_label('block')}] {finding[8:]}"
    return finding


def summarize_check_envelope(
    envelope: Mapping[str, object],
    exit_code: int,
    *,
    manifest_path: str = "",
    already_applied: bool = False,
) -> WritebackSummary:
    """Build the GUI check summary from the shared CLI result envelope."""

    if not envelope.get("ok"):
        error = envelope.get("error")
        message = error.get("message") if isinstance(error, Mapping) else ""
        summary = summarize_check_output("", exit_code or 1, manifest_path=manifest_path)
        if isinstance(message, str) and message.strip():
            return replace(summary, message=message.strip())
        return summary

    result = envelope.get("result")
    check = result.get("check") if isinstance(result, Mapping) else None
    check_summary = dict(check) if isinstance(check, Mapping) else {}
    envelope_status = str(envelope.get("status") or "")
    check_summary.setdefault(
        "safety_level",
        "safe" if envelope_status in {"ready", "ready_with_warnings"} else envelope_status,
    )
    manifest: dict[str, object] = {
        "_manifest_path": manifest_path,
        "last_check_summary": check_summary,
    }
    artifacts = envelope.get("artifacts")
    if isinstance(artifacts, Mapping):
        report_path = artifacts.get("check_report")
        if isinstance(report_path, str) and report_path:
            manifest["last_check_report_path"] = report_path
    if already_applied:
        manifest["applied_at"] = "structured_result"

    summary = summarize_manifest_writeback(manifest)
    if summary is not None:
        return summary
    return summarize_check_output("", exit_code, manifest_path=manifest_path)


def summarize_check_output(
    output: str,
    exit_code: int,
    *,
    manifest_path: str = "",
    already_applied: bool = False,
) -> WritebackSummary:
    if exit_code != 0:
        return WritebackSummary(
            status="failed",
            heading="结果检查失败",
            message="结果检查没有正常完成，请查看诊断日志。",
            facts=[format_manifest_path_fact(manifest_path)] if manifest_path else [],
            findings=[],
            can_apply=False,
            manifest_path=manifest_path,
        )

    parsed = parse_check_output(output)
    safety = parsed.get("safety_status")
    safety_text = safety if isinstance(safety, str) else ""
    check_status = parsed.get("check_status")
    check_status_text = check_status if isinstance(check_status, str) else safety_text
    writeback_gate = parsed.get("writeback_gate")
    can_apply = _can_apply_from_check_fields(writeback_gate, check_status_text, safety_text)

    facts: list[str] = []
    if manifest_path:
        facts.append(format_manifest_path_fact(manifest_path))

    key_facts = _impact_facts(parsed)
    facts.extend(key_facts)

    failure_items = parsed.get("failure_items")
    if isinstance(failure_items, int):
        facts.append(f"失败项：{failure_items}")

    if isinstance(parsed.get("check_failure_report"), str):
        facts.append(f"检查报告：{parsed['check_failure_report']}")
    if isinstance(parsed.get("quality_findings_report"), str):
        facts.append(f"质量检查报告：{parsed['quality_findings_report']}")

    quality_warnings = parsed.get("quality_warnings")
    quality_blockers = parsed.get("quality_blockers")
    if isinstance(quality_warnings, int) or isinstance(quality_blockers, int):
        warning_count = quality_warnings if isinstance(quality_warnings, int) else 0
        blocker_count = quality_blockers if isinstance(quality_blockers, int) else 0
        acknowledged_count = (
            parsed.get("acknowledged_warnings")
            if isinstance(parsed.get("acknowledged_warnings"), int)
            else 0
        )
        quality_decision = str(
            parsed.get("quality_gate_decision")
            or ("needs_review" if warning_count or blocker_count else "pass")
        )
        quality_fact = format_quality_gate_fact(
            {
                "decision": quality_decision,
                "warning_count": warning_count,
                "blocker_count": blocker_count,
                "acknowledged_count": acknowledged_count,
            }
        )
        key_facts.append(quality_fact)
        facts.append(quality_fact)

    findings = [
        _format_check_finding(finding)
        for finding in parsed.get("findings", [])
        if isinstance(finding, str) and finding.strip()
    ]

    if already_applied:
        return WritebackSummary(
            status="applied",
            heading="翻译已写回",
            message="该任务已经写回过，不会再次写回。",
            facts=extend_facts_with_notices(facts, findings),
            findings=findings,
            can_apply=False,
            manifest_path=manifest_path,
        )

    if (
        not isinstance(writeback_gate, str)
        or not writeback_gate.strip()
    ) and safety_text == "safe":
        return WritebackSummary(
            status="stale",
            heading="检查结果已过期",
            message=(
                "最近一次检查缺少 writeback_gate，可能是旧版本检查合同。\n"
                "请点击「重新检查」后再写回。"
            ),
            facts=extend_facts_with_notices(facts, findings),
            key_facts=tuple(key_facts),
            findings=findings,
            can_apply=False,
            manifest_path=manifest_path,
        )

    if can_apply:
        if quality_warnings or quality_blockers or check_status_text == "ready_with_warnings":
            return WritebackSummary(
                status="safe",
                heading="可以写回翻译（有质量报警）",
                message=(
                    "检查结果满足写回条件，但存在需要人工关注的质量问题。"
                    "可先写回，再按规则、文件或严重程度筛选报警并处理。"
                    + QUALITY_DELIVERY_NOTICE
                ),
                facts=extend_facts_with_notices(facts, findings),
                key_facts=tuple(key_facts),
                findings=findings,
                can_apply=True,
                manifest_path=manifest_path,
            )
        return WritebackSummary(
            status="safe",
            heading="可以写回翻译",
            message="检查结果为可写回。写回前请确认已备份项目，写回会修改游戏脚本。",
            facts=extend_facts_with_notices(facts, findings),
            key_facts=tuple(key_facts),
            findings=findings,
            can_apply=True,
            manifest_path=manifest_path,
        )

    if safety_text == "safe" and (
        isinstance(quality_blockers, int) and quality_blockers > 0
    ):
        return WritebackSummary(
            status="block",
            heading="质量规则阻断写回",
            message=(
                f"项目配置把 {quality_blockers} 条质量规则提升为 blocker，"
                "当前不能写回。请先处理对应质量报警并重新检查。"
            ),
            facts=extend_facts_with_notices(facts, findings),
            key_facts=tuple(key_facts),
            findings=findings,
            can_apply=False,
            manifest_path=manifest_path,
        )

    if safety_text == "warn" or check_status_text in {"warn", "blocked", "block"}:
        return WritebackSummary(
            status="warn" if safety_text == "warn" else "block",
            heading="需要先处理问题" if safety_text == "warn" else "当前不能写回",
            message=(
                "检查结果为需处理，暂不能写回。"
                "可先查看问题清单，必要时生成「补译包」并预览；"
                "处理完重新检查后，显示「可写回」才能写入项目。"
            )
            if safety_text == "warn"
            else "检查结果为禁止写回。请修复源文件变化或重新生成任务后再检查。",
            facts=extend_facts_with_notices(facts, findings),
            key_facts=tuple(key_facts),
            findings=findings,
            can_apply=False,
            manifest_path=manifest_path,
        )

    return WritebackSummary(
        status="unknown",
        heading="检查结果不明确",
        message="未能识别检查结果，请查看诊断日志后重新检查。",
        facts=extend_facts_with_notices(facts, findings),
        key_facts=tuple(key_facts),
        findings=findings,
        can_apply=False,
        manifest_path=manifest_path,
    )


def summarize_apply_envelope(
    envelope: Mapping[str, object],
    exit_code: int,
    *,
    manifest_path: str = "",
) -> WritebackSummary:
    """Build the GUI apply summary from the shared CLI result envelope."""

    if not envelope.get("ok"):
        error = envelope.get("error")
        message = error.get("message") if isinstance(error, Mapping) else ""
        summary = summarize_apply_output("", exit_code or 1, manifest_path=manifest_path)
        if isinstance(message, str) and message.strip():
            return replace(summary, message=message.strip())
        return summary

    result = envelope.get("result")
    apply = result.get("apply") if isinstance(result, Mapping) else None
    apply_summary = dict(apply) if isinstance(apply, Mapping) else {}
    if apply_summary.get("mode") == "export-only":
        status = str(apply_summary.get("status") or "exported")
        facts = [format_manifest_path_fact(manifest_path)] if manifest_path else []
        export_root = apply_summary.get("export_root")
        if isinstance(export_root, str) and export_root.strip():
            facts.append(f"导出目录：{export_root.strip()}")
        exported_files = apply_summary.get("exported_files")
        if isinstance(exported_files, int):
            facts.append(f"导出完整文件：{exported_files} 个")
        record_path = apply_summary.get("record_path")
        if isinstance(record_path, str) and record_path.strip():
            facts.append(f"导出记录：{record_path.strip()}")
        if status == "no-op":
            heading = "没有需要导出的文件"
            message = "本次导出为 no-op；没有修改游戏文件或翻译进度。"
        else:
            heading = "翻译文件导出完成"
            message = "已导出完整变更文件；游戏文件和翻译进度未修改。"
        return WritebackSummary(
            status=status,
            heading=heading,
            message=message,
            facts=facts,
            findings=[],
            can_apply=False,
            manifest_path=manifest_path,
        )
    if apply_summary.get("mode") == "apply-export":
        status = str(apply_summary.get("status") or "applied_and_exported")
        facts = [format_manifest_path_fact(manifest_path)] if manifest_path else []
        export_root = apply_summary.get("export_root")
        if isinstance(export_root, str) and export_root.strip():
            facts.append(f"导出目录：{export_root.strip()}")
        exported_files = apply_summary.get("exported_files")
        if isinstance(exported_files, int):
            facts.append(f"导出完整文件：{exported_files} 个")
        applied_files = apply_summary.get("actual_applied_files")
        if not isinstance(applied_files, int):
            applied_files = apply_summary.get("applied_files")
        if isinstance(applied_files, int):
            facts.append(f"写回工作区文件：{applied_files} 个")
        applied_lines = apply_summary.get("applied_lines")
        if isinstance(applied_lines, int):
            facts.append(f"写回译文行：{applied_lines} 处")
        record_path = apply_summary.get("record_path")
        if isinstance(record_path, str) and record_path.strip():
            facts.append(f"导出记录：{record_path.strip()}")
        pending_steps = apply_summary.get("pending_steps")
        if isinstance(pending_steps, list) and pending_steps:
            facts.append(
                "待补记步骤："
                + "、".join(str(step) for step in pending_steps)
            )
        rag_status = apply_summary.get("rag_status")
        if isinstance(rag_status, str) and rag_status not in {
            "",
            "complete",
            "disabled",
        }:
            facts.append(f"RAG 状态：{rag_status}")
        latest_cursor = apply_summary.get("latest_cursor")
        if (
            isinstance(latest_cursor, Mapping)
            and latest_cursor.get("status") == "retained_newer"
        ):
            facts.append("latest 游标：已保留其它操作推进的新值，未回退覆盖")
        recovery_state = apply_summary.get("recovery_state")
        if isinstance(recovery_state, str) and recovery_state not in {"", "none"}:
            facts.append(f"恢复状态：{recovery_state}")
        if status == "no-op":
            heading = "没有需要写回或导出的文件"
            message = "本次操作是 no-op；没有修改游戏文件、导出树或翻译进度。"
        else:
            heading = "写回并导出完成"
            message = (
                "同一份渲染结果已写回游戏脚本并导出；"
                "建议在游戏中抽查关键剧情文本，并按需复核导出文件。"
            )
        return WritebackSummary(
            status=status,
            heading=heading,
            message=message,
            facts=extend_facts_with_notices(facts, []),
            findings=[],
            can_apply=False,
            manifest_path=manifest_path,
        )
    manifest: dict[str, object] = {
        "_manifest_path": manifest_path,
        "applied_at": "structured_result",
        "apply_summary": apply_summary,
    }
    next_manifest = apply_summary.get("next_split_manifest")
    if isinstance(next_manifest, str) and next_manifest:
        manifest["next_split_manifest_path"] = next_manifest

    summary = summarize_manifest_writeback(manifest)
    if summary is not None:
        return replace(summary, heading="翻译写回完成")
    return summarize_apply_output("", exit_code, manifest_path=manifest_path)


def summarize_apply_output(
    output: str,
    exit_code: int,
    *,
    manifest_path: str = "",
) -> WritebackSummary:
    if exit_code != 0:
        return WritebackSummary(
            status="failed",
            heading="写回失败",
            message="写回没有正常完成。可点击「查看写回失败报告」了解原因，或查看诊断日志。",
            facts=[format_manifest_path_fact(manifest_path)] if manifest_path else [],
            findings=[],
            can_apply=False,
            manifest_path=manifest_path,
        )

    facts: list[str] = []
    if manifest_path:
        facts.append(format_manifest_path_fact(manifest_path))

    applied_files = _parse_int_field(output, "Applied files:")
    applied_lines = _parse_int_field(output, "Applied lines:")
    if isinstance(applied_files, int) and isinstance(applied_lines, int):
        facts.append(f"已写回 {applied_files} 个文件，{applied_lines} 处译文行")

    failures_logged = _parse_int_field(output, "Failures logged:")
    if isinstance(failures_logged, int) and failures_logged > 0:
        facts.append(f"失败日志条目：{failures_logged}")

    next_split_manifest = extract_next_split_manifest(output)
    message = "写回已完成。建议在游戏中抽查关键剧情文本。"
    if next_split_manifest:
        facts.append(f"下一拆分包：{next_split_manifest}")
        message = "写回已完成，已切换到下一拆分包；可继续提交后续任务。"

    return WritebackSummary(
        status="applied",
        heading="翻译写回完成",
        message=message,
        facts=facts,
        findings=[],
        can_apply=False,
        manifest_path=manifest_path,
    )


def summarize_manifest_writeback(
    manifest: dict[str, object],
    *,
    current_writeback_gate: dict[str, object] | None = None,
) -> WritebackSummary | None:
    """Summarize the saved check, honoring the current CLI gate when supplied."""
    manifest_path = manifest.get("_manifest_path")
    if not isinstance(manifest_path, str) or not manifest_path.strip():
        manifest_path = ""

    if manifest.get("applied_at"):
        apply_summary = manifest.get("apply_summary")
        facts: list[str] = []
        if manifest_path:
            facts.append(format_manifest_path_fact(manifest_path))
        last_summary = manifest.get("last_check_summary")
        if isinstance(last_summary, dict):
            quality_gate = last_summary.get("quality_gate")
            if isinstance(quality_gate, dict) and (
                int(quality_gate.get("warning_count") or 0) > 0
                or int(quality_gate.get("blocker_count") or 0) > 0
            ):
                facts.append(format_quality_gate_fact(quality_gate, prefix="写回后质量检查"))
        if isinstance(apply_summary, dict):
            applied_files = apply_summary.get("applied_files")
            applied_lines = apply_summary.get("applied_lines")
            if isinstance(applied_files, int) and isinstance(applied_lines, int):
                facts.append(f"已写回 {applied_files} 个文件，{applied_lines} 处译文行")
        next_split_manifest = manifest.get("next_split_manifest_path")
        message = "该任务已经写回过。"
        if isinstance(next_split_manifest, str) and next_split_manifest.strip():
            facts.append(f"下一拆分包：{next_split_manifest.strip()}")
            message = "该任务已经写回过，下一拆分包已准备继续。"
        return WritebackSummary(
            status="applied",
            heading="翻译已写回",
            message=message,
            facts=facts,
            findings=[],
            can_apply=False,
            manifest_path=manifest_path,
        )

    apply_failure_path = manifest.get("last_apply_failure_report_path")
    if isinstance(apply_failure_path, str) and apply_failure_path.strip():
        facts = [format_manifest_path_fact(manifest_path)] if manifest_path else []
        facts.append(f"写回失败报告：{apply_failure_path.strip()}")
        return WritebackSummary(
            status="failed",
            heading="写回失败",
            message="最近一次写回未成功。可点击「查看写回失败报告」了解原因，处理后再重新检查。",
            facts=facts,
            findings=[],
            can_apply=False,
            manifest_path=manifest_path,
        )

    last_summary = manifest.get("last_check_summary")
    if not isinstance(last_summary, dict):
        return None

    safety = last_summary.get("safety_level")
    safety_text = safety if isinstance(safety, str) else ""
    check_status = last_summary.get("check_status")
    check_status_text = check_status if isinstance(check_status, str) else safety_text
    writeback_gate = last_summary.get("writeback_gate")
    can_apply = _can_apply_from_manifest_gate(writeback_gate)
    facts: list[str] = []
    if manifest_path:
        facts.append(format_manifest_path_fact(manifest_path))

    key_facts = _impact_facts(last_summary)
    facts.extend(key_facts)

    failure_items = last_summary.get("failure_items")
    if isinstance(failure_items, int):
        facts.append(f"失败项：{failure_items}")

    report_path = manifest.get("last_check_report_path")
    if isinstance(report_path, str) and report_path.strip():
        facts.append(f"检查报告：{report_path}")

    quality_findings_path = manifest.get("last_quality_findings_path")
    if isinstance(quality_findings_path, str) and quality_findings_path.strip():
        facts.append(f"质量检查报告：{quality_findings_path}")

    quality_gate = last_summary.get("quality_gate")
    if isinstance(quality_gate, dict):
        quality_fact = format_quality_gate_fact(quality_gate)
        key_facts.append(quality_fact)
        facts.append(quality_fact)

    findings: list[str] = []
    safety_reasons = last_summary.get("safety_reasons")
    if isinstance(safety_reasons, dict):
        for level in ("warn", "block"):
            reasons = safety_reasons.get(level)
            if isinstance(reasons, dict):
                for name, count in sorted(reasons.items()):
                    findings.append(f"[{safety_level_label(level)}] {name}: {count}")

    quality_reason_counts = last_summary.get("quality_reason_counts")
    if isinstance(quality_reason_counts, dict):
        for name, count in sorted(quality_reason_counts.items()):
            findings.append(f"[质量报警] {name}: {count}")

    if not isinstance(writeback_gate, dict) and safety_text == "safe":
        return WritebackSummary(
            status="stale",
            heading="检查结果已过期",
            message=(
                "最近一次检查缺少 writeback_gate，可能是旧版本检查合同。\n"
                "请点击「重新检查」后再写回。"
            ),
            facts=extend_facts_with_notices(facts, findings),
            key_facts=tuple(key_facts),
            findings=findings,
            can_apply=False,
            manifest_path=manifest_path,
        )

    if (
        can_apply
        and current_writeback_gate is not None
        and not _can_apply_from_manifest_gate(current_writeback_gate)
    ):
        heading, message = BATCH_CHECK_WORKFLOW_COPY["stale_writeback_gate"]
        return WritebackSummary(
            status="stale",
            heading=heading,
            message=message,
            facts=extend_facts_with_notices(facts, findings),
            key_facts=tuple(key_facts),
            findings=findings,
            can_apply=False,
            manifest_path=manifest_path,
        )

    if can_apply:
        has_warnings = (
            isinstance(quality_gate, dict)
            and (
                int(quality_gate.get("warning_count") or 0) > 0
                or int(quality_gate.get("blocker_count") or 0) > 0
            )
        ) or bool(quality_reason_counts)
        if has_warnings:
            return WritebackSummary(
                status="safe",
                heading="可以写回翻译（有质量报警）",
                message=(
                    "最近一次检查满足写回条件，但存在需要人工关注的质量问题。"
                    "可先写回，再按规则、文件或严重程度筛选报警并处理。"
                    + QUALITY_DELIVERY_NOTICE
                ),
                facts=extend_facts_with_notices(facts, findings),
                key_facts=tuple(key_facts),
                findings=findings,
                can_apply=True,
                manifest_path=manifest_path,
            )
        return WritebackSummary(
            status="safe",
            heading="可以写回翻译",
            message="最近一次检查结果为可写回。写回前请确认已备份项目。",
            facts=extend_facts_with_notices(facts, findings),
            key_facts=tuple(key_facts),
            findings=findings,
            can_apply=True,
            manifest_path=manifest_path,
        )
    if (
        isinstance(quality_gate, dict)
        and int(quality_gate.get("blocker_count") or 0) > 0
        and safety_text == "safe"
    ):
        return WritebackSummary(
            status="block",
            heading="质量规则阻断写回",
            message=(
                "项目配置把质量规则提升为 blocker，当前不能写回。"
                "请先处理对应质量报警并重新检查。"
            ),
            facts=extend_facts_with_notices(facts, findings),
            key_facts=tuple(key_facts),
            findings=findings,
            can_apply=False,
            manifest_path=manifest_path,
        )

    if safety_text == "warn":
        return WritebackSummary(
            status="warn",
            heading="需要先处理问题",
            message=(
                "最近一次检查结果为需处理，暂不能写回。"
                "可先查看问题清单，必要时生成「补译包」并预览；"
                "处理完重新检查后，显示「可写回」才能写入项目。"
            ),
            facts=extend_facts_with_notices(facts, findings),
            key_facts=tuple(key_facts),
            findings=findings,
            can_apply=False,
            manifest_path=manifest_path,
        )
    if safety_text == "block" or check_status_text in {"blocked", "block"}:
        return WritebackSummary(
            status="block",
            heading="当前不能写回",
            message="最近一次检查结果为禁止写回。",
            facts=extend_facts_with_notices(facts, findings),
            key_facts=tuple(key_facts),
            findings=findings,
            can_apply=False,
            manifest_path=manifest_path,
        )
    return None


def idle_writeback_summary() -> WritebackSummary:
    return WritebackSummary(
        status="idle",
        heading="等待翻译完成",
        message="翻译完成并检查结果后，这里会显示是否可以写回。",
        facts=[],
        findings=[],
        can_apply=False,
    )


def idle_writeback_summary_for_work_mode(mode) -> WritebackSummary:
    from gui_qt.work_modes import WorkMode, work_mode_spec

    spec = work_mode_spec(mode)
    if not spec.supports_translation_writeback:
        if spec.mode == WorkMode.SYNC_TRANSLATION:
            message = "同步翻译默认只生成差异预览；确认预览后才会通过同步任务页写回。"
        elif spec.mode == WorkMode.KEYWORD_EXTRACTION:
            message = "关键词模式只生成报告，不会修改游戏脚本。"
        elif spec.mode == WorkMode.REVISION:
            message = (
                "请在「订正」点击「生成订正预览」，或导入润色提案并明确选择候选生成预览；"
                "阅读报告后点击「写回订正」确认。"
            )
        elif spec.mode == WorkMode.SYNC_REVISION:
            message = (
                "同步订正默认只出预览报告；请在「订正」点击「生成订正预览」，阅读报告后点击「写回订正」。"
            )
        elif spec.mode == WorkMode.FINAL_REVIEW:
            message = (
                "最终审校必须先生成问题报告；只有人工选择的问题会进入订正预览，"
                "确认预览后才可写回所选订正。"
            )
        elif spec.mode == WorkMode.PROJECT_ANALYSIS:
            message = (
                "项目分析不会写回游戏脚本。请到左侧「上下文库」使用"
                "「审查内容」核对摘要，确认后再选择「启用到翻译」。"
            )
        elif spec.is_bootstrap:
            message = "预建库只更新本地上下文存储，不会启用普通「写回翻译」按钮。"
        else:
            message = "当前任务不使用普通翻译写回。"
        return WritebackSummary(
            status="idle",
            heading="此模式不写回翻译",
            message=message,
            facts=[],
            findings=[],
            can_apply=False,
        )
    return idle_writeback_summary()


def stale_writeback_summary() -> WritebackSummary:
    return WritebackSummary(
        status="stale",
        heading="写回状态已过期",
        message="项目或任务已切换；请针对当前任务重新检查后再决定是否写回。",
        facts=[],
        findings=[],
        can_apply=False,
    )


def recheck_writeback_ready(
    summary: WritebackSummary,
    *,
    supports_translation_writeback: bool,
) -> bool:
    if not supports_translation_writeback:
        return False
    if not summary.manifest_path:
        return False
    return summary.status not in {"idle", "running"}


def build_recheck_cli_args(manifest_path: str) -> list[str]:
    return ["check", manifest_path, "--output", "json", "--non-interactive"]


def running_writeback_summary(
    *,
    manifest_path: str = "",
    heading: str = "正在写回翻译",
    message: str = "正在写回；完成后这里会显示写回摘要。",
) -> WritebackSummary:
    facts = [format_manifest_path_fact(manifest_path)] if manifest_path else []
    return WritebackSummary(
        status="running",
        heading=heading,
        message=message,
        facts=facts,
        findings=[],
        can_apply=False,
        manifest_path=manifest_path,
    )


def _extract_quality_counts(
    summary: WritebackSummary,
    manifest: Mapping[str, object] | None,
) -> tuple[int, int]:
    warning_count = 0
    blocker_count = 0
    if isinstance(manifest, Mapping):
        last_summary = manifest.get("last_check_summary")
        if isinstance(last_summary, Mapping):
            quality_gate = last_summary.get("quality_gate")
            if isinstance(quality_gate, Mapping):
                try:
                    warning_count = max(int(quality_gate.get("warning_count") or 0), 0)
                except (TypeError, ValueError):
                    warning_count = 0
                try:
                    blocker_count = max(int(quality_gate.get("blocker_count") or 0), 0)
                except (TypeError, ValueError):
                    blocker_count = 0
            if warning_count == 0:
                reason_counts = last_summary.get("quality_reason_counts")
                if isinstance(reason_counts, Mapping):
                    for value in reason_counts.values():
                        try:
                            warning_count += max(int(value or 0), 0)
                        except (TypeError, ValueError):
                            continue
    if warning_count == 0:
        for fact in summary.facts:
            if "质量" not in fact:
                continue
            match = _QUALITY_WARNING_FACT_RE.search(fact)
            if match is not None:
                warning_count = int(match.group(1))
                break
    return warning_count, blocker_count


def build_writeback_info_bar_state(
    summary: WritebackSummary | None,
    *,
    manifest: Mapping[str, object] | None = None,
) -> WritebackInfoBarState:
    """Map the current check summary into a presentation-only InfoBar state."""
    if summary is None or summary.status in _HIDDEN_INFO_BAR_STATUSES:
        return WritebackInfoBarState(visible=False)

    warning_count, blocker_count = _extract_quality_counts(summary, manifest)
    has_quality_findings = any(
        "[质量报警]" in str(item) for item in (summary.findings or ())
    )

    if summary.can_apply:
        if (
            warning_count > 0
            or "有质量报警" in summary.heading
            or has_quality_findings
        ):
            body = (
                WRITEBACK_INFO_BAR_COPY["allow_with_warnings_body"].format(
                    count=warning_count
                )
                if warning_count > 0
                else WRITEBACK_INFO_BAR_COPY["allow_with_warnings_body_unknown"]
            )
            return WritebackInfoBarState(
                visible=True,
                tone="warning",
                title=WRITEBACK_INFO_BAR_COPY["allow_with_warnings_title"],
                message=body,
                action_label=WRITEBACK_INFO_BAR_COPY["view_quality_action"],
                action_kind="open_check_issues",
            )
        return WritebackInfoBarState(
            visible=True,
            tone="success",
            title=WRITEBACK_INFO_BAR_COPY["allow_title"],
            message=WRITEBACK_INFO_BAR_COPY["allow_body"],
        )

    if summary.status == "stale":
        title = WRITEBACK_INFO_BAR_COPY["stale_title"]
    elif blocker_count > 0 or "质量规则阻断" in summary.heading:
        title = WRITEBACK_INFO_BAR_COPY["quality_blocker_title"]
    else:
        title = summary.heading or WRITEBACK_INFO_BAR_COPY["blocked_title"]

    lines = [line.strip() for line in (summary.message or "").splitlines() if line.strip()]
    body = " ".join(lines)
    if body and "重新检查" not in body:
        body = f"{body} {WRITEBACK_INFO_BAR_COPY['recheck_prompt']}"
    elif not body:
        body = WRITEBACK_INFO_BAR_COPY["recheck_prompt"]

    return WritebackInfoBarState(
        visible=True,
        tone="danger",
        title=title,
        message=body,
        action_label=WRITEBACK_INFO_BAR_COPY["recheck_action"],
        action_kind="recheck",
    )
