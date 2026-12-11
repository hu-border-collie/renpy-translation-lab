"""Shared SugarCube project review and checked, independent HTML export."""

from dataclasses import dataclass, replace
from hashlib import sha256
import json
import os

from engine_adapters import InventoryPolicy, ProjectDiscoveryRequest, SugarCubeAdapter
from engine_adapters.contracts import CandidateInventory, ProjectDiscovery
from engine_adapters.coverage import (
    CoverageReport, build_coverage_report, default_coverage_review_path,
    load_review_record, validate_review_record,
)
from engine_adapters.project_config import SugarCubeProjectConfig, read_sugarcube_project_config
from engine_adapters.sugarcube_markup import quality_placeholder_spans
from engine_adapters.sugarcube_resources import relative_resource_kinds
from execution import sugarcube_revisions
from execution.sugarcube_sync import SugarCubeSync
from execution.sync_run_contracts import RunStatus, payload_sha256
from foundation import atomic_io, cli_contract
from quality_review import sugarcube_body_mismatch, translation_quality


CHECK_ARTIFACT = "sugarcube_check"
CHECK_SCHEMA_VERSION = 1
_TRANSACTION = "sugarcube_html_apply"


@dataclass(frozen=True)
class SugarCubeSnapshot:
    settings: SugarCubeProjectConfig
    project: ProjectDiscovery
    inventory: CandidateInventory
    report: CoverageReport
    sync: SugarCubeSync
    review_error: str
    relocation_error: str


def build_snapshot(config, config_file, *, language="schinese", require_review=True, include_scope=True):
    """Bind the current HTML and independent review, optionally resolving translation scope."""
    settings = read_sugarcube_project_config(config, config_file)
    adapter = SugarCubeAdapter(wiki_literals_path=settings.confirmed_wiki_literals_file)
    project = adapter.discover_project(ProjectDiscoveryRequest(str(settings.source_html), "", language))
    relative = relative_resource_kinds(project.source_documents[0].text())
    relocation_error = (
        "SugarCube HTML has relative resource URLs that would break in a relocated preview or output: "
        + ", ".join(relative) if relative else ""
    )
    if require_review and relocation_error:
        raise ValueError(relocation_error)
    inventory = adapter.inventory_candidates(project, InventoryPolicy())
    report = build_coverage_report(
        project, inventory, adapter.audit_extraction(project, inventory),
        adapter_behavior_digest=adapter.behavior_digest(),
    )
    if report.coverage_status == "block":
        raise ValueError("SugarCube coverage is blocked; inspect coverage-status.")
    review_digest, review_error = "", ""
    try:
        record = load_review_record(default_coverage_review_path(settings.root))
        validation = validate_review_record(record, report, inventory)
        if not validation.policy_satisfied:
            raise ValueError(f"Coverage review is {validation.effective_status}.")
        review_digest = validation.coverage_review_digest
    except ValueError as exc:
        review_error = str(exc)
        if require_review:
            raise ValueError(f"SugarCube requires a current coverage review: {exc}") from exc
    project = replace(project, coverage_digest=report.coverage_digest, coverage_review_digest=review_digest)
    eligible = tuple(row.candidate_id for row in inventory.candidates if row.classification == "translatable")
    approved = (settings.candidate_ids or eligible) if include_scope else ()
    sync = SugarCubeSync(adapter, project, inventory, approved, material_identity={
        "project_root": str(settings.root),
        "output_html": str(settings.output_html),
        "coverage_digest": report.coverage_digest,
        "review_digest": review_digest,
    })
    return SugarCubeSnapshot(settings, project, inventory, report, sync, review_error, relocation_error)


def _error(reason, *, code="STALE_CHECK"):
    return cli_contract.MachineContractError(
        reason, code_name=code, suggested_action="run_check_again",
        semantic_exit_code=cli_contract.EXIT_BLOCKED,
    )


def _verified_check(store):
    row = store.get_artifact(kind=CHECK_ARTIFACT)
    if row is None:
        raise _error("SugarCube apply requires a current allowing check. Run check and review the HTML preview.")
    path = store.resolve_artifact_path(row["relative_path"])
    if not path.is_file() or atomic_io.file_sha256(path) != row["sha256"]:
        raise _error("SugarCube check manifest changed.")
    checked = json.loads(path.read_text(encoding="utf-8"))
    if checked.get("schema_version") != CHECK_SCHEMA_VERSION or checked.get("run_id") != store.run_id:
        raise _error("SugarCube check manifest belongs to another run or schema.")
    return path, checked


def _result_binding(store):
    """Hash both the authoritative winners and the published result artifact."""
    row = store.get_artifact(kind="results_jsonl")
    if row is None:
        raise ValueError("SugarCube results artifact is missing; resume the run.")
    result = store.resolve_artifact_path(row["relative_path"])
    if not result.is_file() or atomic_io.file_sha256(result) != row["sha256"]:
        raise ValueError("SugarCube results artifact changed.")
    return {
        "plan": store.get_plan(verify_hash=True)["payload_sha256"],
        "results": row["sha256"],
        "winners": payload_sha256(sorted(store.list_item_results(), key=lambda item: item["item_id"])),
    }


def _evaluate(store, snapshot, *, quality_policy, glossary_file, include_advisories=False):
    binding = _result_binding(store)
    validated, revision_digest = sugarcube_revisions.validated_results(snapshot, store)
    if revision_digest is not None:
        binding["revisions"] = revision_digest
    preview = snapshot.sync.adapter.render_html(
        snapshot.project, validated, snapshot.sync.adapter.read_live_documents(snapshot.project),
        localize_builtin_ui=snapshot.settings.localize_builtin_ui,
    )
    if snapshot.settings.localize_builtin_ui:
        # Keep existing opt-out checks compatible and bind opt-in even when
        # the current runtime already contains the built-in translations.
        binding["localize_builtin_ui"] = True
    quality_manifest = {
        **translation_quality.manifest_quality_policy_fields(runtime_policy=quality_policy),
        "glossary_file": str(glossary_file or ""),
    }
    subjects = [
        {
            "item_id": row.occurrence.occurrence_id,
            "file_rel_path": row.occurrence.unit.file_rel_path,
            "line": row.occurrence.unit.line,
            "source": row.occurrence.unit.text,
            "translation": row.translated_text,
            "unit_role": "choice_label"
            if row.occurrence.locator.locator["kind"] in {"wiki_label", "wiki_bare", "macro_label"}
            else "body",
            "source_placeholder_spans": quality_placeholder_spans(row.occurrence.unit.text),
            "translation_placeholder_spans": quality_placeholder_spans(row.translated_text),
        }
        for row in validated
    ]
    findings = translation_quality.check_quality(subjects, manifest=quality_manifest)
    binding.update({
        "output_html": str(snapshot.settings.output_html),
        "preview_sha256": sha256(preview).hexdigest(),
        "quality_policy": translation_quality.policy_digest(quality_policy),
        "quality_findings": payload_sha256(findings),
    })
    # Report-only diagnostics are outside the writeback binding and are not
    # recomputed during apply. Existing checks still authorize the same bytes.
    if include_advisories and quality_manifest["quality_policy"]["enabled"]:
        advisories = sugarcube_body_mismatch.find_body_mismatches(snapshot.project, validated)
        if advisories:
            findings.extend(advisories)
            findings.sort(key=lambda finding: (finding['file'], finding['line'], finding['reason_code']))
    quality_gate = translation_quality.summarize_quality_gate(findings)
    return binding, preview, quality_gate, findings


def _output_digest(path):
    if not path.exists():
        return None
    if not path.is_file():
        raise ValueError("SugarCube output path is not a file.")
    return atomic_io.file_sha256(path)


def check_run(store, load_snapshot, *, quality_policy=None, glossary_file=""):
    """Publish the latest structural and quality decision, with a bound HTML preview."""
    prior = None
    if store.get_artifact(kind=CHECK_ARTIFACT) is not None:
        try:
            _, prior = _verified_check(store)
        except (ValueError, OSError, cli_contract.MachineContractError):
            pass
    store.delete_artifact(kind=CHECK_ARTIFACT)
    expected = store.build_snapshot()["progress"]["items"]["expected"]
    summary = {"expected_items": expected, "valid_items": 0, "safety_level": "block"}
    checked = {"schema_version": CHECK_SCHEMA_VERSION, "run_id": store.run_id, "last_check_summary": summary}
    revision_digest = sugarcube_revisions.revision_digest(store)
    if revision_digest is not None:
        checked["revision_sha256"] = revision_digest
    reason, quality_blockers, already_applied = "", 0, False
    try:
        if store.get_run()["status"] != RunStatus.COMPLETED.value:
            raise ValueError("SugarCube check requires a completed run with every selected item valid.")
        snapshot = load_snapshot()
        binding, preview, quality_gate, findings = _evaluate(
            store, snapshot, quality_policy=quality_policy, glossary_file=glossary_file, include_advisories=True,
        )
        summary.update(valid_items=expected, safety_level="safe", quality_gate=quality_gate)
        quality_blockers = quality_gate["blocker_count"]
        output = _output_digest(snapshot.settings.output_html)
        if output is not None:
            prior_gate = ((prior or {}).get("last_check_summary") or {}).get("writeback_gate") or {}
            already_applied = (
                output == binding["preview_sha256"] and (prior or {}).get("binding") == binding
                and (prior_gate.get("decision") == "allow" or (prior or {}).get("already_applied"))
            )
            if not already_applied:
                raise ValueError("SugarCube output already exists or was modified; choose a new output.")
        checked.update(binding=binding, already_applied=already_applied)
        findings_path = store.resolve_artifact_path("sugarcube_quality.jsonl")
        atomic_io.atomic_write_jsonl(findings_path, findings)
        checked["last_quality_findings_path"] = str(findings_path)
        if not quality_blockers:
            path = store.resolve_artifact_path("sugarcube_preview.html")
            atomic_io.atomic_write_many_bytes(
                [(path, preview)], journal_path=store.run_dir / ".sugarcube_preview_transaction.json",
                transaction_kind="sugarcube_html_preview",
            )
            checked["preview_html"] = str(path)
    except (OSError, ValueError) as exc:
        reason = str(exc)
        summary["safety_level"] = "block"
    allow = not (reason or quality_blockers or already_applied)
    summary["writeback_gate"] = {
        "decision": "allow" if allow else "deny", "can_apply": allow,
        "blocker_count": int(bool(reason)) + quality_blockers,
        "structural_blocker_count": int(bool(reason)), "quality_blocker_count": quality_blockers,
        "reason": reason,
    }
    summary["check_status"] = (
        "already_applied" if already_applied and not (reason or quality_blockers)
        else translation_quality.overall_check_status(summary["writeback_gate"], summary.get("quality_gate") or {})
    )
    path = store.resolve_artifact_path("sugarcube_check.json")
    atomic_io.atomic_write_json(path, checked)
    store.put_artifact(kind=CHECK_ARTIFACT, relative_path=path.name,
                       sha256_digest=atomic_io.file_sha256(path), schema_version=CHECK_SCHEMA_VERSION)
    return {**checked, "_manifest_path": str(path)}


def apply_run(store, load_snapshot, *, quality_policy=None, glossary_file=""):
    """Revalidate the latest check and publish only its verified preview bytes."""
    path, checked = _verified_check(store)
    if checked.get("revision_sha256") != sugarcube_revisions.revision_digest(store):
        raise _error("SugarCube translations were revised. Run check again and review the new HTML preview.")
    gate = checked["last_check_summary"]["writeback_gate"]
    if gate["decision"] != "allow" and not checked.get("already_applied"):
        reason = gate.get("reason")
        detail = f" {reason}" if reason else ""
        raise _error(f"The latest SugarCube check denied writeback.{detail}")
    try:
        snapshot = load_snapshot()
        binding, preview, quality_gate, _ = _evaluate(
            store, snapshot, quality_policy=quality_policy, glossary_file=glossary_file,
        )
        bound_preview = store.resolve_artifact_path("sugarcube_preview.html")
        if (
            binding != checked.get("binding") or quality_gate["blocker_count"]
            or not bound_preview.is_file()
            or atomic_io.file_sha256(bound_preview) != binding["preview_sha256"]
        ):
            raise ValueError("SugarCube source, results, quality policy, export settings or preview changed.")
        target = snapshot.settings.output_html
        journal = store.run_dir / ".sugarcube_apply_transaction.json"
        lock_name = payload_sha256(os.path.normcase(target)) + ".lock"
        lock_dir = getattr(store, "output_lock_dir", store.run_dir.parent / ".sugarcube_output_locks")
        with atomic_io.exclusive_file_lock(lock_dir / lock_name,
                                           timeout=0.1):
            atomic_io.recover_atomic_write_transaction(
                journal, expected_transaction_kind=_TRANSACTION, verify_targets=True,
            )
            digest = _output_digest(target)
            if digest not in (None, binding["preview_sha256"]) or (checked.get("already_applied") and digest is None):
                raise ValueError("SugarCube output already exists or was modified.")
            if digest is None:
                def validate_commit():
                    current = load_snapshot()
                    if (current.sync.source_identity != snapshot.sync.source_identity
                            or current.settings.localize_builtin_ui != snapshot.settings.localize_builtin_ui):
                        raise ValueError("SugarCube project changed during export.")

                atomic_io.atomic_write_many_bytes(
                    [(target, preview)], journal_path=journal, transaction_kind=_TRANSACTION,
                    expected_preimages={target: None}, post_commit_validator=validate_commit,
                )
    except atomic_io.AtomicFileLockTimeoutError as exc:
        raise cli_contract.MachineContractError(
            'Another SugarCube apply holds the output lock.', code_name='SYNC_RUN_BUSY',
            suggested_action='retry_apply', retryable=True,
        ) from exc
    except (OSError, ValueError, atomic_io.AtomicWriteTransactionError) as exc:
        raise _error(str(exc)) from exc
    return {
        "_manifest_path": str(path), "durable_check_binding": binding, "state": "applied",
        "last_apply_result": "already_applied" if digest is not None else "applied",
        "applied_files": [str(target)], "summary": {"applied_file_count": 1},
    }
