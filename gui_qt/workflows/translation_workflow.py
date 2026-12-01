"""Batch translation workflow state for the GUI.

This module only plans and interprets CLI steps. The GUI still executes the
existing command-line tool through ``CliRunner``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath

from execution.batch_resume import TERMINAL_FAILURE_STATES
from foundation import cli_contract
from foundation.project_asset_paths import canonical_abs_path

from gui_qt.workflows.batch_workflow_support import (
    build_recover_submit_cli_args,
    build_submit_cli_args,
    load_cost_estimate_facts_from_manifest,
    load_non_chinese_rules_facts_from_manifest,
    load_target_language_facts_from_manifest,
    machine_output_args,
    output_blocked_by_max_cost,
    output_blocked_by_uncertain_submit,
    uncertain_submit_failure_message,
)
from gui_qt.user_copy import (
    BATCH_CHECK_WORKFLOW_COPY,
    TRANSLATION_WORKFLOW_COPY,
    TRANSLATION_WORKFLOW_STEP_COPY,
    check_status_label,
    format_job_state_fact,
    format_manifest_path_fact,
    format_quality_gate_fact,
    job_state_label,
    safety_level_label,
)

@dataclass(frozen=True)
class WorkflowStep:
    key: str
    args: list[str]
    heading: str
    message: str
    script_basename: str = "gemini_translate_batch.py"


@dataclass(frozen=True)
class WorkflowUpdate:
    status: str
    heading: str
    message: str
    facts: list[str]
    should_continue: bool = False
    timeline_step_key: str | None = None
    batch_writeback_gate: dict[str, object] | None = None


def build_export_writeback_cli_args(
    manifest_path: str,
    *,
    mode: str,
    export_root: str,
    output_json: bool = True,
    non_interactive: bool = True,
) -> list[str]:
    """Build the shared apply CLI args for the GUI export executor."""

    normalized_mode = str(mode or "").strip()
    if normalized_mode not in {"export-only", "apply-export"}:
        raise ValueError(f"Unsupported export writeback mode: {mode!r}")
    manifest = str(manifest_path or "").strip()
    destination = str(export_root or "").strip()
    if not manifest or not destination:
        raise ValueError("manifest_path and export_root are required")
    option = "--export-only" if normalized_mode == "export-only" else "--export-dir"
    args = ["apply", manifest, option, destination]
    if output_json:
        args.extend(["--output", "json"])
    if non_interactive:
        args.append("--non-interactive")
    return args




STEP_TEXT = TRANSLATION_WORKFLOW_STEP_COPY


def extract_created_package_path(output: str) -> str:
    return _extract_line_value(output, "Created batch package:")


def _result_envelope(output: str) -> dict[str, object] | None:
    try:
        return cli_contract.parse_result_envelope(output)
    except ValueError:
        return None


def extract_manifest_path(output: str) -> str:
    envelope = _result_envelope(output)
    artifacts = envelope.get("artifacts") if envelope else None
    if isinstance(artifacts, Mapping):
        manifest = artifacts.get("manifest")
        if isinstance(manifest, str) and manifest.strip():
            return manifest.strip()
    return _extract_line_value(output, "Manifest:")


def extract_job_state(output: str) -> str:
    envelope = _result_envelope(output)
    if envelope:
        status = envelope.get("status")
        if isinstance(status, str):
            return status.strip()
    return _extract_line_value(output, "State:")


def extract_safety_status(output: str) -> str:
    envelope = _result_envelope(output)
    if envelope:
        status = envelope.get("status")
        if isinstance(status, str):
            return status.strip()
    return _extract_line_value(output, "Safety status:")


def extract_check_status(output: str) -> str:
    envelope = _result_envelope(output)
    if envelope:
        check = envelope.get("result")
        if isinstance(check, Mapping):
            check = check.get("check")
        if isinstance(check, Mapping):
            status = check.get("check_status") or check.get("safety_level")
            if isinstance(status, str) and status.strip():
                return status.strip()
        status = envelope.get("status")
        if isinstance(status, str) and status.strip():
            return status.strip()
    return _extract_line_value(output, "Check status:") or extract_safety_status(output)


def extract_quality_gate(output: str) -> dict[str, object]:
    envelope = _result_envelope(output)
    if envelope:
        check = envelope.get("result")
        if isinstance(check, Mapping):
            check = check.get("check")
        if isinstance(check, Mapping):
            gate = check.get("quality_gate")
            if isinstance(gate, Mapping):
                return dict(gate)

    gate: dict[str, object] = {}
    decision = ""
    for prefix in ("Quality gate:", "Sync quality gate:", "Sync apply quality gate:"):
        decision = _extract_line_value(output, prefix)
        if decision:
            break
    if decision:
        decision_match = re.match(r"^[A-Za-z_]{2,}", decision)
        gate["decision"] = (
            decision_match.group(0).strip()
            if decision_match
            else decision.split(",", 1)[0].strip()
        )
    for prefix, key in (
        ("Quality warnings:", "warning_count"),
        ("Quality blockers:", "blocker_count"),
        ("Acknowledged warnings:", "acknowledged_count"),
    ):
        value = _extract_line_value(output, prefix)
        try:
            gate[key] = int(value)
        except (TypeError, ValueError):
            pass
    warnings_match = re.search(r"warnings=(\d+)", output)
    if warnings_match:
        gate["warning_count"] = int(warnings_match.group(1))
    blockers_match = re.search(r"blockers=(\d+)", output)
    if blockers_match:
        gate["blocker_count"] = int(blockers_match.group(1))
    if not gate.get("decision") and gate.get("warning_count") is not None:
        gate["decision"] = "needs_review"
    return gate


def extract_error_message(output: str) -> str:
    envelope = _result_envelope(output)
    error = envelope.get("error") if envelope else None
    if isinstance(error, Mapping):
        message = error.get("message")
        if isinstance(message, str):
            return message.strip()
    return ""


_QUOTA_TEXT_MARKERS = ("RESOURCE_EXHAUSTED", "Quota/resource limit hit")
_QUOTA_STATUS_PATTERN = re.compile(r"(?<!\d)429(?!\d)")


def output_has_quota_error(output: str) -> bool:
    """Return whether a failed step reported a provider quota/rate limit.

    When stdout is a structured result envelope only its error message is
    inspected, so counts or paths elsewhere in the result cannot match. A bare
    HTTP status ``429`` must stand alone (``4290 items`` does not match).
    """
    text = output
    if _result_envelope(output) is not None:
        text = extract_error_message(output)
    if any(marker in text for marker in _QUOTA_TEXT_MARKERS):
        return True
    return bool(_QUOTA_STATUS_PATTERN.search(text))


def extract_suggested_split_command(output: str) -> str:
    return _extract_line_value(output, "Suggested split command:")


def manifest_path_for_package(package_path: str) -> str:
    if (
        re.match(r"^[A-Za-z]:", package_path)
        or package_path.startswith("\\\\")
        or "\\" in package_path
    ):
        return str(PureWindowsPath(package_path) / "manifest.json")
    return str(PurePosixPath(package_path) / "manifest.json")


def _extract_line_value(output: str, prefix: str) -> str:
    pattern = re.compile(rf"^\s*{re.escape(prefix)}\s*(.+?)\s*$", re.MULTILINE)
    match = pattern.search(output)
    return match.group(1).strip() if match else ""


class TranslationWorkflow:
    def __init__(
        self,
        pending_steps: list[str],
        manifest_path: str = "",
        *,
        submit_max_cost: float | None = None,
        retry_parent_manifest_path: str = "",
        profile_id: str = "",
    ):
        self._pending_steps = list(pending_steps)
        self.manifest_path = manifest_path
        self.submit_max_cost = submit_max_cost
        self.retry_parent_manifest_path = retry_parent_manifest_path
        self.profile_id = str(profile_id or "").strip()
        self.only_query = False

    @classmethod
    def start_new(
        cls,
        *,
        submit_max_cost: float | None = None,
        profile_id: str = "",
    ) -> "TranslationWorkflow":
        return cls(
            ["build", "submit", "status"],
            submit_max_cost=submit_max_cost,
            profile_id=profile_id,
        )

    @classmethod
    def resume_latest(
        cls,
        manifest_path: str,
        *,
        submit_max_cost: float | None = None,
    ) -> "TranslationWorkflow":
        return cls(["status"], manifest_path=manifest_path, submit_max_cost=submit_max_cost)

    @classmethod
    def resume_manifest(
        cls,
        manifest_path: str,
        *,
        submit_max_cost: float | None = None,
        retry_parent_manifest_path: str = "",
    ) -> "TranslationWorkflow":
        return cls(
            ["inspect"], manifest_path=manifest_path, submit_max_cost=submit_max_cost,
            retry_parent_manifest_path=retry_parent_manifest_path,
        )

    def current_step(self) -> WorkflowStep | None:
        if not self._pending_steps:
            return None
        key = self._pending_steps[0]
        heading, message = STEP_TEXT[key]
        return WorkflowStep(
            key=key,
            args=self._args_for_step(key),
            heading=heading,
            message=message,
        )

    def complete_current_step(self, exit_code: int, output: str) -> WorkflowUpdate:
        if not self._pending_steps:
            return WorkflowUpdate(
                status="failed",
                heading=TRANSLATION_WORKFLOW_COPY["anomaly_heading"],
                message=TRANSLATION_WORKFLOW_COPY["anomaly_message"],
                facts=[],
            )

        key = self._pending_steps.pop(0)
        if exit_code != 0:
            self._pending_steps.clear()
            return self._finish_failed_step(key, output)

        if key == "build":
            return self._finish_build(output)
        if key in {"submit", "resume-submit", "recover-submit"}:
            manifest_path = extract_manifest_path(output)
            if manifest_path:
                self.manifest_path = manifest_path
        if key in {"inspect", "status"}:
            return self._finish_status(key, output)
        if key == "check":
            return self._finish_check(output)
        if key == "merge-retry":
            manifest_path = extract_manifest_path(output)
            if manifest_path:
                self.manifest_path = manifest_path
            elif self.retry_parent_manifest_path:
                self.manifest_path = self.retry_parent_manifest_path
            return self._continue_or_finish()
        if key == "check-parent":
            if self.retry_parent_manifest_path:
                self.manifest_path = self.retry_parent_manifest_path
            self.retry_parent_manifest_path = ""
            return self._finish_check(output)

        return self._continue_or_finish()

    def _finish_failed_step(self, key: str, output: str) -> WorkflowUpdate:
        structured_error = extract_error_message(output)
        message = structured_error or TRANSLATION_WORKFLOW_COPY[
            "step_failed_fallback"
        ].format(step_heading=STEP_TEXT[key][0])
        extra_facts: list[str] = []
        if key in {"submit", "resume-submit", "recover-submit"} and output_blocked_by_max_cost(output):
            message = TRANSLATION_WORKFLOW_COPY["max_cost_blocked_message"]
            extra_facts.append(TRANSLATION_WORKFLOW_COPY["max_cost_blocked_fact"])
        elif key in {"submit", "resume-submit", "recover-submit"} and output_blocked_by_uncertain_submit(output):
            message = uncertain_submit_failure_message(output)
            extra_facts.append(TRANSLATION_WORKFLOW_COPY["uncertain_submit_fact"])
        elif key == "submit" and output_has_quota_error(output):
            message = TRANSLATION_WORKFLOW_COPY["quota_blocked_message"]
            extra_facts.append(TRANSLATION_WORKFLOW_COPY["quota_blocked_fact"])
            command = extract_suggested_split_command(output)
            if command:
                extra_facts.append(
                    TRANSLATION_WORKFLOW_COPY["split_command_fact"].format(command=command)
                )

        return WorkflowUpdate(
            status="failed",
            heading=TRANSLATION_WORKFLOW_COPY["failed_heading"],
            message=message,
            facts=self._facts(extra_facts),
        )

    def _finish_build(self, output: str) -> WorkflowUpdate:
        manifest_path = extract_manifest_path(output)
        package_path = extract_created_package_path(output)
        envelope = _result_envelope(output)
        if not manifest_path and not package_path:
            if (
                envelope and envelope.get("status") == "no_work"
            ) or "No pending lines to translate." in output:
                self._pending_steps.clear()
                return WorkflowUpdate(
                    status="done",
                    heading=TRANSLATION_WORKFLOW_COPY["no_work_heading"],
                    message=TRANSLATION_WORKFLOW_COPY["no_work_message"],
                    facts=[],
                )
            self._pending_steps.clear()
            return WorkflowUpdate(
                status="failed",
                heading=TRANSLATION_WORKFLOW_COPY["build_failed_heading"],
                message=TRANSLATION_WORKFLOW_COPY["build_failed_message"],
                facts=[],
            )

        self.manifest_path = manifest_path or manifest_path_for_package(package_path)
        extra_facts = load_target_language_facts_from_manifest(self.manifest_path)
        extra_facts.extend(load_non_chinese_rules_facts_from_manifest(self.manifest_path))
        extra_facts.extend(load_cost_estimate_facts_from_manifest(self.manifest_path))
        return self._continue_or_finish(extra_facts=extra_facts)

    def _finish_status(self, key: str, output: str) -> WorkflowUpdate:
        envelope = _result_envelope(output)
        result = (
            envelope["result"]
            if envelope and envelope["ok"] and envelope["command"] == "status"
            else {}
        )
        action = result.get("next_action")
        state = extract_job_state(output)
        facts = [format_job_state_fact(state)]
        if not result or "next_action" not in result:
            if state not in TERMINAL_FAILURE_STATES and state not in {
                "JOB_STATE_PENDING", "JOB_STATE_RUNNING",
            }:
                self._pending_steps.clear()
                heading, message = BATCH_CHECK_WORKFLOW_COPY["missing_resume_action"]
                return WorkflowUpdate("failed", heading, message, self._facts(facts))

        if key == "inspect":
            parent = _stripped(result.get("retry_parent_manifest_path"))
            expected_parent = self.retry_parent_manifest_path
            if expected_parent and (
                not parent or os.path.normcase(canonical_abs_path(parent))
                != os.path.normcase(canonical_abs_path(expected_parent))
            ):
                self._pending_steps.clear()
                heading, message = BATCH_CHECK_WORKFLOW_COPY["retry_parent_mismatch"]
                return WorkflowUpdate("failed", heading, message, self._facts(facts))
            self.retry_parent_manifest_path = parent
        if self.only_query and state == "JOB_STATE_SUCCEEDED":
            self._pending_steps.clear()
            return WorkflowUpdate(
                status="ready",
                heading=TRANSLATION_WORKFLOW_COPY["query_succeeded_heading"],
                message=TRANSLATION_WORKFLOW_COPY["query_succeeded_message"],
                facts=self._facts(facts),
            )
        if not self.only_query:
            steps = {
                "": [],
                "check": ["check"],
                "download": ["download", "check"],
            }
            if key == "inspect":
                steps.update({
                    "status": ["status"],
                    "recover-submit": ["recover-submit", "status"],
                    "submit": ["submit", "status"],
                    "resume-submit": ["resume-submit", "status"],
                })
            if isinstance(action, str) and action in steps and state not in TERMINAL_FAILURE_STATES:
                self._pending_steps[:] = steps[action]
                if not action and not self.retry_parent_manifest_path:
                    gate = result.get("writeback_gate")
                    return self._continue_or_finish(
                        extra_facts=facts,
                        batch_writeback_gate=dict(gate) if isinstance(gate, Mapping) else {},
                    )
                return self._continue_or_finish(extra_facts=facts)
        if state in TERMINAL_FAILURE_STATES:
            self._pending_steps.clear()
            return WorkflowUpdate(
                status="failed",
                heading=TRANSLATION_WORKFLOW_COPY["terminal_failed_heading"],
                message=TRANSLATION_WORKFLOW_COPY["terminal_failed_message"].format(
                    state_label=job_state_label(state)
                ),
                facts=self._facts([format_job_state_fact(state)]),
            )

        self._pending_steps.clear()
        state_text = state or TRANSLATION_WORKFLOW_COPY["unknown_state"]
        return WorkflowUpdate(
            status="waiting",
            heading=TRANSLATION_WORKFLOW_COPY["waiting_heading"],
            message=TRANSLATION_WORKFLOW_COPY["waiting_message"],
            facts=self._facts([format_job_state_fact(state_text)]),
        )

    def _finish_check(self, output: str) -> WorkflowUpdate:
        envelope = _result_envelope(output)
        result = (
            envelope["result"]
            if envelope and envelope["ok"] and envelope["command"] == "check"
            else {}
        )
        check = result.get("check")
        gate = check.get("writeback_gate") if isinstance(check, Mapping) else None
        decision = gate.get("decision") if isinstance(gate, Mapping) else None
        status = extract_check_status(output)
        quality_gate = extract_quality_gate(output)
        blocked_status = status in {"warn", "block", "blocked"}
        label = (
            safety_level_label(status) if status in {"safe", "warn", "block"}
            else check_status_label(status)
        )
        facts = []
        if decision == "allow" or blocked_status:
            facts.append(
                TRANSLATION_WORKFLOW_COPY["check_result_fact"].format(label=label)
            )
        if quality_gate.get("warning_count"):
            facts.append(format_quality_gate_fact(quality_gate))

        if decision == "allow":
            if self.retry_parent_manifest_path and result.get("next_action") == "merge-retry":
                self._pending_steps[:] = ["merge-retry", "check-parent"]
                return self._continue_or_finish(extra_facts=facts)
            if self.retry_parent_manifest_path:
                heading, message = BATCH_CHECK_WORKFLOW_COPY["missing_retry_action"]
            elif status == "ready_with_warnings" or quality_gate.get("warning_count"):
                heading = TRANSLATION_WORKFLOW_COPY["check_warnings_heading"]
                message = TRANSLATION_WORKFLOW_COPY["check_warnings_message"]
            else:
                heading = TRANSLATION_WORKFLOW_COPY["check_ready_heading"]
                message = TRANSLATION_WORKFLOW_COPY["check_ready_message"]
        elif decision == "deny" or blocked_status:
            heading = (
                TRANSLATION_WORKFLOW_COPY["check_blocked_retry_heading"]
                if self.retry_parent_manifest_path
                else TRANSLATION_WORKFLOW_COPY["check_blocked_heading"]
            )
            check_label = (
                label if blocked_status
                else BATCH_CHECK_WORKFLOW_COPY["blocked_label"]
            )
            template = (
                TRANSLATION_WORKFLOW_COPY["check_blocked_retry_message"]
                if self.retry_parent_manifest_path
                else TRANSLATION_WORKFLOW_COPY["check_blocked_message"]
            )
            message = template.format(check_label=check_label)
        else:
            heading, message = BATCH_CHECK_WORKFLOW_COPY["missing_writeback_decision"]

        self._pending_steps.clear()
        return WorkflowUpdate(status="done", heading=heading, message=message, facts=self._facts(facts))

    def _continue_or_finish(
        self,
        extra_facts: list[str] | None = None,
        *,
        batch_writeback_gate: dict[str, object] | None = None,
    ) -> WorkflowUpdate:
        next_step = self.current_step()
        if next_step is None:
            return WorkflowUpdate(
                status="done",
                heading=TRANSLATION_WORKFLOW_COPY["done_heading"],
                message=TRANSLATION_WORKFLOW_COPY["done_message"],
                facts=self._facts(extra_facts),
                batch_writeback_gate=batch_writeback_gate,
            )
        return WorkflowUpdate(
            status="running",
            heading=next_step.heading,
            message=next_step.message,
            facts=self._facts(extra_facts),
            should_continue=True,
        )

    def _args_for_step(self, key: str) -> list[str]:
        if key == "inspect":
            return machine_output_args(["status", self.manifest_path, "--local"])
        if key == "merge-retry":
            return machine_output_args(
                [
                    "merge-retry", self.retry_parent_manifest_path, self.manifest_path,
                    "--require-checked-retry",
                ]
            )
        if key == "check-parent":
            return machine_output_args(["check", self.retry_parent_manifest_path])
        if key == "build":
            args = [key]
            if self.profile_id:
                args.extend(["--profile", self.profile_id])
            return machine_output_args(args)
        if not self.manifest_path:
            return [key]
        if key in {"submit", "resume-submit"}:
            return build_submit_cli_args(
                self.manifest_path, self.submit_max_cost, resume=key == "resume-submit",
            )
        if key == "recover-submit":
            return build_recover_submit_cli_args(self.manifest_path)
        if key in {"status", "download", "check"}:
            return machine_output_args([key, self.manifest_path])
        return [key, self.manifest_path]

    def _facts(self, extra_facts: list[str] | None = None) -> list[str]:
        facts: list[str] = []
        if self.manifest_path:
            facts.append(format_manifest_path_fact(self.manifest_path))
        if extra_facts:
            facts.extend(extra_facts)
        return facts


def _stripped(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""
