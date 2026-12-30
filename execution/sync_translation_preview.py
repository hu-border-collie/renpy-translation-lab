"""Preview artifacts and guarded apply for synchronous translation."""

from __future__ import annotations

import difflib
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable

from foundation.atomic_io import (
    atomic_write_json,
    atomic_write_many_lines,
    atomic_write_many_bytes,
    atomic_write_text,
    file_sha256,
    recover_atomic_write_transaction,
    sha256_text,
)

from quality_review import durable_quality_ack, translation_quality
from quality_review import translation_plan


SCHEMA = "sync_translation_preview"
VERSION = 1


def _validate_translation_plan_binding(manifest: dict[str, Any]) -> None:
    """Validate optional P3 plan identity against its preview/writeback data."""
    payload = manifest.get("translation_plan")
    if payload is None:
        return  # Legacy preview manifests remain readable and applicable.
    if not isinstance(payload, dict):
        raise ValueError("Sync preview translation_plan must be an object.")
    if int(payload.get("schema_version") or 0) != translation_plan.PLAN_SCHEMA_VERSION:
        raise ValueError("Unsupported sync TranslationPlan schema version.")
    if payload.get("execution_strategy") != translation_plan.STRATEGY_SYNC:
        raise ValueError("Sync preview is bound to a non-sync TranslationPlan.")
    fingerprint_payload = dict(payload)
    fingerprint_payload.pop("run_id", None)
    fingerprint_payload.pop("plan_fingerprint", None)
    expected_fingerprint = translation_plan.short_fingerprint(
        translation_plan.canonical_json(fingerprint_payload)
    )
    recorded_fingerprint = str(payload.get("plan_fingerprint") or "")
    if not recorded_fingerprint or recorded_fingerprint != expected_fingerprint:
        raise ValueError("Sync TranslationPlan fingerprint is invalid.")
    if str(manifest.get("plan_fingerprint") or "") != recorded_fingerprint:
        raise ValueError("Sync preview plan fingerprint does not match its plan.")

    recorded_ids = [str(item) for item in manifest.get("request_ids") or []]
    planned_ids = [
        str((item or {}).get("request_id") or "")
        for item in payload.get("request_summaries") or []
    ]
    if recorded_ids != planned_ids:
        raise ValueError("Sync preview request ids do not match its TranslationPlan.")

    identity = payload.get("source_identity") or {}
    file_digests: dict[str, str] = {}
    for raw_path, digest in dict(identity.get("file_digests") or {}).items():
        normalized_path = _safe_relative_path(raw_path)
        if normalized_path in file_digests:
            raise ValueError(
                "Sync TranslationPlan contains duplicate normalized file digests: "
                f"file={normalized_path}."
            )
        file_digests[normalized_path] = str(digest or "")
    for entry in manifest.get("files") or []:
        relative_path = _safe_relative_path(entry.get("relative_path"))
        if relative_path not in file_digests:
            raise ValueError(
                "Sync preview file is missing from its TranslationPlan source "
                f"digests: file={relative_path}."
            )
        expected_digest = file_digests[relative_path]
        if identity.get('engine') == 'rpgmaker_mv':
            expected_digest = (identity.get('material_identity') or {}).get('target_files', {}).get(relative_path)
        if str(entry.get("source_sha256") or "") != expected_digest:
            raise ValueError(
                "Sync preview source digest does not match its TranslationPlan: "
                f"file={relative_path}."
            )
        writeback_plan = entry.get("writeback_plan")
        if not isinstance(writeback_plan, dict):
            continue
        # WritebackPlan source fingerprints are per-file live snapshots.
        bindings = (
            ("engine", "engine"),
            ("adapter_version", "adapter_version"),
        )
        for plan_key, identity_key in bindings:
            expected = str(identity.get(identity_key) or "")
            actual = (
                str(writeback_plan.get(plan_key) or "")
                if plan_key in writeback_plan
                else "<missing>"
            )
            if actual != expected:
                raise ValueError(
                    "Sync preview writeback plan binding mismatch: "
                    f"file={relative_path}, field={plan_key}, "
                    f"expected={expected!r}, actual={actual!r}."
                )


def _canonical(path: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.realpath(os.path.abspath(os.fspath(path))))


def _safe_relative_path(value: Any) -> str:
    text = str(value or "").replace("\\", "/").strip()
    path = PurePosixPath(text)
    if (
        not text
        or path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
        or (path.parts and ":" in path.parts[0])
    ):
        raise ValueError(f"Unsafe sync preview relative path: {value!r}")
    return path.as_posix()


def _inside(base: Path, candidate: Path) -> bool:
    try:
        candidate.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def _artifact_path(package_dir: Path, value: Any) -> Path:
    relative = _safe_relative_path(value)
    candidate = package_dir.joinpath(*PurePosixPath(relative).parts)
    if not _inside(package_dir, candidate):
        raise ValueError(f"Sync preview artifact escapes its package: {value!r}")
    return candidate


def resolve_preview_artifact_path(
    package_dir: str | os.PathLike[str], value: Any
) -> Path:
    """Resolve one bound preview artifact path inside its package directory.

    This is the read-side counterpart of the path rules used while writing a
    preview.  Absolute paths, ``..`` traversal and symlink escapes raise
    ``ValueError`` so callers can report ``unknown`` instead of reading an
    unbound file.
    """
    return _artifact_path(Path(package_dir), value)


def _fingerprint_payload(manifest: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "schema": manifest.get("schema"),
        "version": manifest.get("version"),
        "created_at": manifest.get("created_at"),
        "project_root": manifest.get("project_root"),
        "tl_dir": manifest.get("tl_dir"),
        "report_path": manifest.get("report_path"),
        "report_sha256": manifest.get("report_sha256"),
        "summary": manifest.get("summary"),
        "files": manifest.get("files"),
    }
    for key in (
        "quality_policy",
        "quality_policy_digest",
        "quality_glossary_file",
        "quality_glossary_digest",
        "last_quality_findings_path",
        "quality_findings_sha256",
        "quality_findings_digest",
        "quality_finding_schema_version",
        "quality_rule_schema_version",
    ):
        if key in manifest:
            payload[key] = manifest.get(key)
    if "prompt_context" in manifest:
        payload["prompt_context"] = manifest.get("prompt_context")
    if "failures" in manifest:
        payload["failures"] = manifest.get("failures")
    if "model_contract" in manifest:
        payload["model_contract"] = manifest.get("model_contract")
    for key in (
        "translation_plan",
        "translation_plan_diagnostics",
        "plan_fingerprint",
        "request_ids",
        "external_check_binding",
        "material_snapshots",
    ):
        if key in manifest:
            payload[key] = manifest.get(key)
    return payload


def _fingerprint(manifest: dict[str, Any]) -> str:
    encoded = json.dumps(
        _fingerprint_payload(manifest),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _deserialize_writeback_plan(payload: Any):
    """Reconstruct a validated writeback plan from persisted manifest JSON.

    The payload must contain every plan and operation field consumed by
    ``render_writeback_plan``, with numeric line and column coordinates. Shape
    and coercion failures are normalized to ``ValueError`` so preview apply can
    reject malformed or edited manifests through one public failure mode.
    """

    from engine_adapters.contracts import (
        SOURCE_JSON_WRITEBACK_PLAN_SCHEMA_VERSION,
        WRITEBACK_PLAN_SCHEMA_VERSION,
        WritebackOperation,
        WritebackPlan,
    )

    if not isinstance(payload, dict):
        raise ValueError("Sync preview writeback plan must be an object.")
    raw_operations = payload.get("operations")
    if not isinstance(raw_operations, list):
        raise ValueError("Sync preview writeback plan operations must be a list.")
    operations = []
    schema = payload.get("writeback_plan_schema_version")
    if type(schema) is not int or schema != SOURCE_JSON_WRITEBACK_PLAN_SCHEMA_VERSION:
        # Preserve the existing schema-1 reader's numeric coercion. Opting in
        # to source-copy semantics still requires an actual JSON integer 2.
        try:
            schema = int(schema)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Unsupported sync preview writeback plan schema version.") from exc
        if schema != WRITEBACK_PLAN_SCHEMA_VERSION:
            raise ValueError("Unsupported sync preview writeback plan schema version.")
    source_copy = schema == SOURCE_JSON_WRITEBACK_PLAN_SCHEMA_VERSION
    target_snapshot = payload.get("target_snapshot_fingerprint", "")
    if source_copy:
        if not isinstance(target_snapshot, str) or not target_snapshot:
            raise ValueError("Source-copy writeback plans require a target snapshot fingerprint.")
    elif target_snapshot:
        raise ValueError("Schema 1 writeback plans cannot bind a separate target snapshot.")
    operation_fields = (
        "operation_id",
        "kind",
        "occurrence_id",
        "target_root",
        "target_rel_path",
        "expected_file_sha256",
        "line",
        "start_col",
        "end_col",
        "expected_fragment_sha256",
        "expected_text_digest",
        "replacement_fragment",
        "validation_digest",
    )
    try:
        for raw_operation in raw_operations:
            if not isinstance(raw_operation, dict):
                raise ValueError("Sync preview writeback operation must be an object.")
            values = {field: raw_operation[field] for field in operation_fields}
            values["line"] = int(values["line"])
            values["start_col"] = int(values["start_col"])
            values["end_col"] = int(values["end_col"])
            raw_end_line = raw_operation.get("end_line")
            if raw_end_line is not None:
                values["end_line"] = int(raw_end_line)
            raw_json_path = raw_operation.get("target_json_path", [])
            if not isinstance(raw_json_path, list) or any(
                not (
                    (isinstance(part, str) if not source_copy else type(part) is str and bool(part))
                    or (source_copy and type(part) is int and part >= 0)
                )
                for part in raw_json_path
            ):
                raise ValueError("Sync preview writeback target_json_path has invalid key/index types.")
            values["target_json_path"] = tuple(raw_json_path)
            operations.append(WritebackOperation(**values))
        return WritebackPlan(
            engine=str(payload["engine"]),
            adapter_version=str(payload["adapter_version"]),
            project_identity_digest=str(payload["project_identity_digest"]),
            source_snapshot_fingerprint=str(payload["source_snapshot_fingerprint"]),
            coverage_digest=str(payload.get("coverage_digest") or ""),
            coverage_review_digest=str(payload.get("coverage_review_digest") or ""),
            operations=tuple(operations),
            plan_digest=str(payload["plan_digest"]),
            writeback_plan_schema_version=schema,
            target_snapshot_fingerprint=target_snapshot,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid sync preview writeback plan: {exc}") from exc


def create_sync_preview(
    *,
    log_dir: str | os.PathLike[str],
    project_root: str | os.PathLike[str],
    tl_dir: str | os.PathLike[str],
    files: Iterable[dict[str, Any]],
    failures: Iterable[dict[str, Any]] = (),
    contract_diagnostics: dict[str, Any] | None = None,
    prompt_context: dict[str, Any] | None = None,
    quality_policy: dict[str, Any] | None = None,
    glossary_file: str | os.PathLike[str] = "",
    translation_plan_payload: dict[str, Any] | None = None,
    request_ids: Iterable[str] = (),
    durable_check_binding: dict[str, Any] | None = None,
    external_check_binding: dict[str, Any] | None = None,
    material_snapshot: Any = None,
) -> tuple[str, dict[str, Any]]:
    """Persist source/proposed snapshots, a unified diff, and a bound manifest.

    ``contract_diagnostics`` stores final validation, retry, and unresolved-item
    details in the bound manifest; those details are covered by its fingerprint.
    ``prompt_context`` records the local-context settings, macro identity, and
    per-batch context construction facts used for the run; when present it is
    also covered by the fingerprint so a changed macro/settings file invalidates
    an old preview at apply time.

    Structurally validated sync candidates passed through each file's
    ``quality_subjects`` list are run through the shared mechanical quality
    rules.  Findings are persisted next to the preview diff as
    ``quality_findings.jsonl`` and summarized by the same ``quality_gate``
    contract as Batch check.
    """
    if durable_check_binding is not None:
        gate = dict(durable_check_binding.get('writeback_gate') or {})
        if gate.get('decision') != translation_quality.GATE_ALLOW:
            raise ValueError(
                'Durable Sync preview requires a fresh check with writeback_gate=allow.'
            )
    created = datetime.now(timezone.utc)
    run_name = created.strftime("%Y%m%dT%H%M%S.%fZ")
    failure_entries = []
    for item in failures:
        entry = {
            "relative_path": str(item.get("relative_path") or ""),
            "reason_code": str(item.get("reason_code") or "adapter.writeback.block"),
            "message": str(item.get("message") or ""),
        }
        if item.get("item_id"):
            entry["item_id"] = str(item.get("item_id"))
        failure_entries.append(entry)
    contract = dict(contract_diagnostics or {})
    package_dir = Path(log_dir) / "sync_runs" / run_name
    package_dir.mkdir(parents=True, exist_ok=False)

    material_snapshots = None
    if material_snapshot is not None:
        material_snapshots = {}
        writes = []
        for label, documents in (('source', material_snapshot.project.source_documents),
                                 ('target', material_snapshot.project.target_documents)):
            material_snapshots[label] = []
            for document in documents:
                relative = _safe_relative_path(document.file_rel_path)
                snapshot_rel = f'material/{label}/{relative}'
                writes.append((_artifact_path(package_dir, snapshot_rel), document.content))
                material_snapshots[label].append({
                    'relative_path': relative, 'snapshot_path': snapshot_rel, 'sha256': document.sha256})
        atomic_write_many_bytes(writes, journal_path=package_dir / '.material_transaction.json')

    entries: list[dict[str, Any]] = []
    quality_subjects: list[dict[str, Any]] = []
    report_lines = [
        "# Synchronous translation preview\n\n",
        f"Created: {created.isoformat()}\n\n",
    ]
    total_items = 0

    for raw in files:
        relative_path = _safe_relative_path(raw.get("relative_path"))
        source_text = str(raw.get("source_text", ""))
        preview_text = str(raw.get("preview_text", ""))
        if source_text == preview_text:
            continue

        source_rel = f"source/{relative_path}"
        preview_rel = f"preview/{relative_path}"
        source_path = _artifact_path(package_dir, source_rel)
        preview_path = _artifact_path(package_dir, preview_rel)
        atomic_write_text(source_path, source_text, encoding="utf-8")
        atomic_write_text(preview_path, preview_text, encoding="utf-8")

        progress_entries = [str(item) for item in raw.get("progress_entries") or []]
        translated_items = int(raw.get("translated_items") or len(progress_entries))
        total_items += translated_items
        entries.append(
            {
                "relative_path": relative_path,
                "source_snapshot_path": source_rel,
                "preview_path": preview_rel,
                "source_sha256": str(raw.get("source_sha256") or sha256_text(source_text)),
                "source_snapshot_sha256": sha256_text(source_text),
                "preview_sha256": sha256_text(preview_text),
                "progress_entries": progress_entries,
                "translated_items": translated_items,
            }
        )
        if raw.get("writeback_plan") is not None:
            entries[-1]["writeback_plan"] = raw.get("writeback_plan")
        if raw.get("prompt_context") is not None:
            entries[-1]["prompt_context"] = raw.get("prompt_context")
        for subject in raw.get("quality_subjects") or []:
            if not isinstance(subject, dict):
                continue
            normalized_subject = dict(subject)
            normalized_subject.setdefault("file_rel_path", relative_path)
            quality_subjects.append(normalized_subject)
        report_lines.extend(
            difflib.unified_diff(
                source_text.splitlines(keepends=True),
                preview_text.splitlines(keepends=True),
                fromfile=f"a/{relative_path}",
                tofile=f"b/{relative_path}",
            )
        )
        if report_lines and not report_lines[-1].endswith("\n"):
            report_lines[-1] += "\n"
        report_lines.append("\n")

    report_path = package_dir / "preview.diff"
    atomic_write_text(report_path, "".join(report_lines), encoding="utf-8")

    effective_quality_policy = translation_quality.normalize_policy(quality_policy)
    glossary_text = str(glossary_file or "").strip()
    quality_glossary_map = translation_quality.load_glossary_map(
        glossary_text,
        base_dir=os.path.realpath(os.path.abspath(os.fspath(project_root))),
    )
    if not quality_glossary_map and glossary_text:
        quality_glossary_map = translation_quality.load_glossary_map(glossary_text)
    quality_glossary_digest = translation_quality.glossary_digest(
        quality_glossary_map
    )
    quality_findings = translation_quality.check_quality(
        quality_subjects,
        policy=effective_quality_policy,
        glossary_map=quality_glossary_map,
    )
    quality_findings_path = package_dir / "quality_findings.jsonl"
    translation_quality.write_findings(quality_findings_path, quality_findings)
    quality_gate = translation_quality.summarize_quality_gate(quality_findings)

    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "version": VERSION,
        "state": "preview_ready",
        "created_at": created.isoformat(),
        "project_root": os.path.realpath(os.path.abspath(os.fspath(project_root))),
        "tl_dir": os.path.realpath(os.path.abspath(os.fspath(tl_dir))),
        **({'material_snapshots': material_snapshots} if material_snapshots is not None else {}),
        "report_path": "preview.diff",
        "report_sha256": file_sha256(report_path),
        "summary": {
            "files_changed": len(entries),
            "translated_items": total_items,
            "failure_files": len(failure_entries),
            "adapter_writeback_status": "partial" if failure_entries else "pass",
            "model_contract_status": (
                "partial"
                if (
                    contract.get("unresolved_ids")
                    or contract.get("terminal_reason_counts")
                )
                else "pass"
            ),
            "model_contract_first_pass_valid": int(
                contract.get("first_pass_valid") or 0
            ),
            "model_contract_expected": int(contract.get("final_expected") or 0),
            "model_contract_final_valid": int(contract.get("final_valid") or 0),
            "model_contract_targeted_retries": int(
                contract.get("targeted_retry_requests") or 0
            ),
            "model_contract_unresolved": len(contract.get("unresolved_ids") or []),
            "quality_gate": quality_gate,
            "quality_findings_count": len(quality_findings),
            "quality_finding_schema_version": (
                translation_quality.QUALITY_FINDING_SCHEMA_VERSION
            ),
            "quality_rule_schema_version": (
                translation_quality.QUALITY_RULE_SCHEMA_VERSION
            ),
            "quality_policy_digest": translation_quality.policy_digest(
                effective_quality_policy
            ),
            "quality_findings_digest": translation_quality.findings_digest(
                quality_findings
            ),
            "quality_glossary_path": glossary_text,
            "quality_glossary_digest": quality_glossary_digest,
            "quality_glossary_entries": len(quality_glossary_map),
            "quality_glossary_loaded": bool(
                not glossary_text or quality_glossary_map
            ),
        },
        "files": entries,
        "failures": failure_entries,
        "model_contract": contract,
        "quality_policy": effective_quality_policy,
        "quality_policy_digest": translation_quality.policy_digest(
            effective_quality_policy
        ),
        "quality_glossary_file": glossary_text,
        "quality_glossary_digest": quality_glossary_digest,
        "last_quality_findings_path": "quality_findings.jsonl",
        "quality_findings_sha256": file_sha256(quality_findings_path),
        "quality_findings_digest": translation_quality.findings_digest(
            quality_findings
        ),
        "quality_finding_schema_version": (
            translation_quality.QUALITY_FINDING_SCHEMA_VERSION
        ),
        "quality_rule_schema_version": (
            translation_quality.QUALITY_RULE_SCHEMA_VERSION
        ),
    }
    if prompt_context is not None:
        manifest["prompt_context"] = dict(prompt_context)
    if translation_plan_payload is not None:
        manifest["translation_plan"] = dict(translation_plan_payload)
        manifest["plan_fingerprint"] = str(
            translation_plan_payload.get("plan_fingerprint") or ""
        )
        manifest["request_ids"] = [str(item) for item in request_ids]
        manifest["translation_plan_diagnostics"] = {
            "code": "TRANSLATION_PLAN_CURRENT",
            "mode": "current",
            **translation_plan.summarize_request_diagnostics(
                translation_plan_payload.get("request_summaries") or []
            ),
        }
        _validate_translation_plan_binding(manifest)
    if durable_check_binding is not None:
        manifest['durable_check_binding'] = dict(durable_check_binding)
    if external_check_binding is not None:
        manifest['external_check_binding'] = dict(external_check_binding)
    manifest["preview_fingerprint"] = _fingerprint(manifest)
    manifest_path = package_dir / "manifest.json"
    atomic_write_json(manifest_path, manifest, ensure_ascii=False, indent=2)
    return str(manifest_path), manifest


def load_sync_preview(manifest_path: str | os.PathLike[str]) -> dict[str, Any]:
    path = Path(manifest_path).resolve()
    try:
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read sync preview manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Sync preview manifest must be a JSON object.")
    if manifest.get("schema") != SCHEMA or manifest.get("version") != VERSION:
        raise ValueError("Unsupported sync preview manifest schema or version.")
    if not isinstance(manifest.get("files"), list):
        raise ValueError("Sync preview manifest files must be a list.")
    if manifest.get("preview_fingerprint") != _fingerprint(manifest):
        raise ValueError("Sync preview manifest changed after preview generation.")
    if isinstance(manifest.get("translation_plan"), dict):
        manifest["_translation_plan_compatibility"] = {
            "code": "TRANSLATION_PLAN_CURRENT",
            "mode": "current",
            "message": "TranslationPlan and request bindings are available.",
        }
    else:
        manifest["_translation_plan_compatibility"] = {
            "code": "TRANSLATION_PLAN_LEGACY_FALLBACK",
            "mode": "legacy",
            "message": (
                "Legacy Sync preview has no TranslationPlan/request binding; "
                "the historical source, artifact, quality, and adapter checks "
                "still apply. Regenerate for current plan diagnostics."
            ),
        }
    manifest["_manifest_path"] = str(path)
    return manifest


def _validate_durable_check_binding(binding):
    """Verify the artifact hashes and original writeback decision for a durable preview."""
    if not isinstance(binding, dict):
        raise ValueError('Durable Sync check binding is invalid.')
    gate = binding.get('writeback_gate')
    if not isinstance(gate, dict) or gate.get('decision') != translation_quality.GATE_ALLOW:
        raise ValueError('Durable Sync check did not allow writeback.')
    for label in ('run_manifest', 'results', 'targets', 'check_manifest'):
        artifact = binding.get(label)
        if not isinstance(artifact, dict):
            raise ValueError(f'Durable Sync {label} binding is missing.')
        artifact_path = Path(str(artifact.get('path') or '')).resolve()
        expected_sha = str(artifact.get('sha256') or '')
        if not artifact_path.is_file() or file_sha256(artifact_path) != expected_sha:
            raise ValueError(
                f'Durable Sync {label} changed after the checked preview was generated.'
            )
    check_path = Path(str(binding['check_manifest'].get('path') or ''))
    try:
        check_manifest = json.loads(check_path.read_text(encoding='utf-8-sig'))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'Durable Sync check manifest is unreadable: {exc}') from exc
    check_summary = check_manifest.get('last_check_summary') or {}
    if check_summary.get('check_fingerprint') != binding.get('check_fingerprint'):
        raise ValueError('Durable Sync check fingerprint is stale.')
    if (check_summary.get('writeback_gate') or {}).get('decision') != translation_quality.GATE_ALLOW:
        raise ValueError('Durable Sync check no longer allows writeback.')
    # Older checks predate the separate digest of the run-level findings report.
    findings_sha = check_summary.get('quality_findings_sha256')
    if findings_sha:
        report = check_path.with_name('quality_findings.jsonl')
        if not report.is_file() or file_sha256(report) != findings_sha:
            raise ValueError('Durable Sync quality findings changed after check.')
    reviewed = durable_quality_ack.restore(check_manifest, check_path)
    return reviewed['last_check_summary'].get('quality_gate')


def prepare_sync_preview_apply(
    manifest_path: str | os.PathLike[str],
    *,
    active_project_root: str | os.PathLike[str],
    active_tl_dir: str | os.PathLike[str],
    active_quality_policy: dict[str, Any] | None = None,
    active_glossary_file: str | os.PathLike[str] | None = None,
    loaded_manifest: dict[str, Any] | None = None,
    active_material_loader: Callable[[], dict] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate every source and artifact before the first project write."""
    manifest = loaded_manifest if loaded_manifest is not None else load_sync_preview(manifest_path)
    _validate_translation_plan_binding(manifest)
    durable_binding = manifest.get('durable_check_binding')
    reviewed_gate = None
    if durable_binding is not None:
        reviewed_gate = _validate_durable_check_binding(durable_binding)
    external_binding = manifest.get('external_check_binding')
    if external_binding is not None:
        from execution.external_translation_work import validate_preview_binding
        validate_preview_binding(manifest)
    if manifest.get("state") == "applied" and durable_binding is None and external_binding is None:
        raise ValueError("Sync preview has already been applied.")
    if _canonical(manifest.get("project_root", "")) != _canonical(active_project_root):
        raise ValueError("Sync preview belongs to a different project.")
    if _canonical(manifest.get("tl_dir", "")) != _canonical(active_tl_dir):
        raise ValueError("Sync preview belongs to a different translation directory.")
    if manifest.get("quality_rule_schema_version") not in {
        None,
        translation_quality.QUALITY_RULE_SCHEMA_VERSION,
    }:
        raise ValueError(
            "Quality rules changed since sync preview; regenerate the preview."
        )
    summary = manifest.get("summary") or {}
    quality_gate = summary.get("quality_gate")
    if isinstance(quality_gate, dict) and int(
        quality_gate.get("blocker_count") or 0
    ) > 0:
        raise ValueError(
            "Sync preview has quality blockers; resolve them and regenerate "
            "the preview before applying."
        )
    if isinstance(active_quality_policy, dict):
        expected_digest = summary.get("quality_policy_digest")
        current_digest = translation_quality.policy_digest(
            translation_quality.normalize_policy(active_quality_policy)
        )
        if expected_digest and current_digest != expected_digest:
            raise ValueError(
                "Quality policy changed since sync preview; regenerate the preview."
            )
    active_glossary_text = str(active_glossary_file or "").strip()
    if (
        active_glossary_file is not None
        and "quality_glossary_file" in manifest
        and active_glossary_text != str(manifest.get("quality_glossary_file") or "")
    ):
        raise ValueError(
            "Quality glossary changed since sync preview; regenerate the preview."
        )
    if active_glossary_file is not None and "quality_glossary_digest" in manifest:
        current_glossary_map = translation_quality.load_glossary_map(
            active_glossary_text,
            base_dir=os.path.realpath(
                os.path.abspath(os.fspath(active_project_root))
            ),
        )
        if not current_glossary_map and active_glossary_text:
            current_glossary_map = translation_quality.load_glossary_map(
                active_glossary_text
            )
        current_glossary_digest = translation_quality.glossary_digest(
            current_glossary_map
        )
        expected_glossary_digest = (
            manifest.get("quality_glossary_digest")
            or summary.get("quality_glossary_digest")
        )
        if current_glossary_digest != expected_glossary_digest:
            raise ValueError(
                "Quality glossary content changed since sync preview; "
                "regenerate the preview."
            )

    package_dir = Path(manifest["_manifest_path"]).parent
    if manifest.get("last_quality_findings_path"):
        quality_report_path = _artifact_path(
            package_dir,
            manifest.get("last_quality_findings_path"),
        )
        if not quality_report_path.is_file():
            raise ValueError("Sync preview quality findings are missing.")
        if file_sha256(quality_report_path) != manifest.get("quality_findings_sha256"):
            raise ValueError("Sync preview quality findings changed after preview generation.")
    report_path = _artifact_path(package_dir, manifest.get("report_path"))
    if not report_path.is_file() or file_sha256(report_path) != manifest.get("report_sha256"):
        raise ValueError("Sync preview diff report changed after preview generation.")
    target_root = Path(active_tl_dir).resolve()
    frozen_material = None
    if manifest.get('material_snapshots') is not None:
        from engine_adapters.contracts import SourceDocument
        from execution.mv_sync import require_material_fresh
        identity = (manifest.get('translation_plan') or {}).get('source_identity') or {}
        if (identity.get('engine') != 'rpgmaker_mv' or not manifest.get('durable_check_binding')
                or active_material_loader is None):
            raise ValueError('MV dual snapshots require a durable check and active material validation.')
        expected = identity.get('material_identity') or {}
        require_material_fresh(expected, active_material_loader(), applied_files={
            entry['relative_path']: entry['preview_sha256'] for entry in manifest['files']})
        frozen_material = {}
        for label, identity_key in (('source', 'source_files'), ('target', 'target_files')):
            documents = []
            for row in manifest['material_snapshots'].get(label) or []:
                relative = _safe_relative_path(row.get('relative_path'))
                path = _artifact_path(package_dir, row.get('snapshot_path'))
                content = path.read_bytes()
                digest = hashlib.sha256(content).hexdigest()
                if digest != row.get('sha256'):
                    raise ValueError(f'MV frozen snapshot changed: {label}/{relative}.')
                documents.append(SourceDocument(relative, str(path), len(content), digest, content))
            digests = {doc.file_rel_path: doc.sha256 for doc in documents}
            if len(digests) != len(documents) or digests != expected.get(identity_key):
                raise ValueError(f'MV {label} snapshots do not match frozen material.')
            frozen_material[label] = tuple(documents)
    prepared: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in manifest["files"]:
        if not isinstance(entry, dict):
            raise ValueError("Sync preview file entry must be an object.")
        relative_path = _safe_relative_path(entry.get("relative_path"))
        if relative_path in seen:
            raise ValueError(f"Duplicate sync preview path: {relative_path}")
        seen.add(relative_path)
        target = target_root.joinpath(*PurePosixPath(relative_path).parts)
        if not _inside(target_root, target):
            raise ValueError(f"Sync preview target escapes TL_DIR: {relative_path}")
        source_snapshot = _artifact_path(package_dir, entry.get("source_snapshot_path"))
        preview_path = _artifact_path(package_dir, entry.get("preview_path"))
        if not target.is_file() or not source_snapshot.is_file() or not preview_path.is_file():
            raise ValueError(f"Sync preview file is missing: {relative_path}")
        if file_sha256(source_snapshot) != entry.get("source_snapshot_sha256"):
            raise ValueError(f"Sync preview source snapshot changed: {relative_path}")
        if file_sha256(preview_path) != entry.get("preview_sha256"):
            raise ValueError(f"Sync preview proposed file changed: {relative_path}")
        current_sha = file_sha256(target)
        source_sha = str(entry.get("source_sha256") or "")
        preview_sha = str(entry.get("preview_sha256") or "")
        if current_sha not in {source_sha, preview_sha}:
            raise ValueError(f"Source changed after sync preview: {relative_path}")
        preview_text = preview_path.read_bytes().decode("utf-8")
        writeback_plan_payload = entry.get("writeback_plan")
        if writeback_plan_payload is not None:
            from engine_adapters.contracts import SourceDocument
            from engine_adapters.writeback import render_writeback_plan

            source_content = source_snapshot.read_bytes()
            source_document = SourceDocument(
                file_rel_path=relative_path,
                file_path=str(target),
                size=len(source_content),
                sha256=hashlib.sha256(source_content).hexdigest(),
                content=source_content,
            )
            plan = _deserialize_writeback_plan(writeback_plan_payload)
            if plan.writeback_plan_schema_version == 2:
                if frozen_material is None:
                    raise ValueError('MV source/target snapshots are missing.')
                rendered_by_file = render_writeback_plan(plan, frozen_material['source'],
                                                       live_targets=frozen_material['target'])
            else:
                rendered_by_file = render_writeback_plan(plan, (source_document,))
            rendered_text = "".join(rendered_by_file.get(relative_path, ()))
            if source_content.startswith(b"\xef\xbb\xbf") and not rendered_text.startswith("\ufeff"):
                rendered_text = "\ufeff" + rendered_text
            if rendered_text != preview_text:
                raise ValueError(
                    f"Sync preview writeback plan does not match proposed file: {relative_path}"
                )
        prepared.append(
            {
                "entry": entry,
                "target": target,
                "preview_text": preview_text,
                "already_applied": current_sha == preview_sha,
            }
        )
    # Keep preview validation on the original bytes. Only the returned status
    # reflects review decisions, which cannot authorize or alter a write.
    if reviewed_gate is not None:
        manifest = {**manifest, "summary": {**summary, "quality_gate": reviewed_gate}}
    return manifest, prepared


def _load_durable_apply_state(path, manifest, file_paths):
    """Read resumable post-write work for this checked preview."""
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Durable Sync apply state is unreadable.") from exc
    if not isinstance(state, dict) or state.get("preview_fingerprint") != manifest["preview_fingerprint"]:
        raise ValueError("Durable Sync apply state belongs to a different preview.")
    for kind in ("pending_progress", "pending_history"):
        paths = state.get(kind)
        if not isinstance(paths, list) or any(
            not isinstance(path, str) or path not in file_paths for path in paths
        ):
            raise ValueError(f"Durable Sync apply state has invalid {kind}.")
    return state


def inspect_durable_post_apply(manifest, *, active_tl_dir, recovery_only=False):
    """Identify a post-write check and report the first changed target, if any."""
    package_dir = Path(manifest["_manifest_path"]).parent
    state_path = package_dir / "apply_state.json"
    entries = manifest["files"]
    state = _load_durable_apply_state(
        state_path, manifest, {entry["relative_path"] for entry in entries},
    )
    if state is None and recovery_only:
        raise ValueError("Durable Sync history recovery state is missing.")
    if state is None:
        return "", ""
    history_pending = bool(state["pending_history"])
    if not history_pending and state["pending_progress"]:
        return "", ""
    if (package_dir / ".sync_writeback_transaction.json").exists():
        raise ValueError("Durable Sync writeback was interrupted. Repeat apply to recover its transaction.")

    target_root = Path(active_tl_dir).resolve()
    if _canonical(manifest.get("tl_dir", "")) != _canonical(active_tl_dir):
        raise ValueError("Sync preview belongs to a different translation directory.")
    status = "ready_with_warnings" if history_pending else "already_applied"
    already_written = recovery_only or state.get("state") == "applied" or bool(state.get("applied_at"))
    for entry in entries:
        relative = _safe_relative_path(entry["relative_path"])
        target = target_root.joinpath(*PurePosixPath(relative).parts)
        if not _inside(target_root, target):
            raise ValueError(f"Sync preview target escapes TL_DIR: {relative}")
        if not target.is_file() or file_sha256(target) != entry["preview_sha256"]:
            # Pending history still belongs to the original writeback. A
            # completed receipt may instead go through a fresh writeback check.
            return (status if history_pending and already_written else ""), relative
    return status, ""


def apply_sync_preview(
    manifest_path: str | os.PathLike[str],
    *,
    active_project_root: str | os.PathLike[str],
    active_tl_dir: str | os.PathLike[str],
    on_file_applied: Callable[[dict[str, Any]], None] | None = None,
    on_file_already_applied: Callable[[dict[str, Any]], None] | None = None,
    on_pending_history: Callable[[dict[str, Any]], bool] | None = None,
    schedule_history: bool = False,
    active_quality_policy: dict[str, Any] | None = None,
    active_glossary_file: str | os.PathLike[str] | None = None,
    allow_external: bool = False,
    active_material_loader: Callable[[], dict] | None = None,
    history_recovery_only: bool = False,
) -> dict[str, Any]:
    """Apply the validated preview and finish its recorded post-write work.

    For Durable Sync, the caller holds the run's check/apply lock. Its checked
    manifest stays immutable, while the sidecar records work before writeback
    and keeps it pending until the corresponding callback succeeds.
    """
    manifest_file = Path(manifest_path).resolve()
    loaded_preview = load_sync_preview(manifest_path)
    external = loaded_preview.get('external_check_binding') is not None
    if external and not allow_external:
        raise ValueError('External work must be applied through work-apply under its coordinator lock.')
    transaction_path = manifest_file.parent / ".sync_writeback_transaction.json"
    if history_recovery_only:
        if transaction_path.exists():
            raise ValueError("History recovery requires a completed writeback transaction.")
    else:
        recover_atomic_write_transaction(transaction_path, verify_targets=True)
    # A post-write retry proves the original output below. Live quality
    # settings authorize new writes only.
    manifest, prepared = prepare_sync_preview_apply(
        manifest_path,
        active_project_root=active_project_root,
        active_tl_dir=active_tl_dir,
        active_quality_policy=None if history_recovery_only else active_quality_policy,
        active_glossary_file=None if history_recovery_only else active_glossary_file,
        loaded_manifest=loaded_preview,
        active_material_loader=active_material_loader,
    )
    durable = manifest.get("durable_check_binding") is not None
    state_path = manifest_file.parent / "apply_state.json"
    all_paths = {item["entry"]["relative_path"] for item in prepared}
    previous = _load_durable_apply_state(state_path, manifest, all_paths) if durable else None
    write_items = [item for item in prepared if not item["already_applied"]]
    if history_recovery_only:
        if previous is None:
            raise ValueError("Durable Sync history recovery state is missing.")
        if write_items:
            raise ValueError("History recovery requires the already written translations.")
    writes = [
        (item["target"], item["preview_text"].splitlines(keepends=True))
        for item in write_items
    ]
    pending_progress: set[str] = set()
    pending_history: set[str] = set()
    apply_state: dict[str, Any] = {"preview_fingerprint": manifest["preview_fingerprint"]}

    def save_apply_state():
        apply_state["pending_progress"] = sorted(pending_progress)
        apply_state["pending_history"] = sorted(pending_history)
        atomic_write_json(state_path, apply_state, ensure_ascii=False, indent=2)

    if durable:
        write_paths = {item["entry"]["relative_path"] for item in write_items}
        if previous is not None:
            apply_state = previous
            pending_progress.update(previous["pending_progress"])
            pending_history.update(previous["pending_history"])
        elif manifest.get("applied_at"):
            apply_state["applied_at"] = manifest["applied_at"]

        # Adopt an older preview on first use. Its already written files may
        # have been interrupted before reaching their post-write callbacks.
        if on_file_applied is not None:
            pending_progress.update(
                all_paths if previous is None and manifest.get("state") != "applied" else write_paths
            )
        if schedule_history:
            pending_history.update(all_paths if previous is None else write_paths)
        if previous is None or write_paths:
            save_apply_state()

    applied_paths: list[str] = []
    try:
        if writes:
            commit_guards: dict[str, Any] = {}
            has_material_snapshots = manifest.get("material_snapshots") is not None
            if durable or external or has_material_snapshots:
                commit_guards["expected_preimages"] = {
                    item["target"]: item["entry"]["source_sha256"] for item in write_items
                }
            if has_material_snapshots:
                from execution.mv_sync import require_material_fresh

                def validate_material_commit():
                    require_material_fresh(
                        manifest['translation_plan']['source_identity']['material_identity'],
                        active_material_loader(), applied_files={
                            entry['relative_path']: entry['preview_sha256'] for entry in manifest['files']})

                commit_guards["post_commit_validator"] = validate_material_commit
            if external:
                from execution.external_translation_work import validate_preview_binding

                def validate_external_commit():
                    # MachineContractError is a SystemExit; normalize it so the
                    # existing transaction rolls back immediately on a refusal.
                    try:
                        validate_preview_binding(manifest)
                    except SystemExit as exc:
                        raise ValueError(str(exc)) from exc

                commit_guards["post_commit_validator"] = validate_external_commit
            atomic_write_many_lines(
                writes,
                journal_path=transaction_path,
                encoding="utf-8",
                **commit_guards,
            )
        for item in prepared:
            entry = item["entry"]
            path = entry["relative_path"]
            applied_paths.append(path)
            if durable:
                if path in pending_progress and on_file_applied is not None:
                    on_file_applied(entry)
                    pending_progress.remove(path)
                    save_apply_state()
                if path in pending_history and on_pending_history is not None and on_pending_history(entry):
                    pending_history.remove(path)
                    save_apply_state()
            else:
                callback = on_file_already_applied if item["already_applied"] else on_file_applied
                if callback is not None:
                    callback(entry)
    except Exception as exc:
        if durable:
            apply_state.update(state="apply_failed", last_apply_failure=str(exc))
            save_apply_state()
        else:
            manifest.update(state="apply_failed", last_apply_failure=str(exc))
            atomic_write_json(manifest_file, _public_manifest(manifest), ensure_ascii=False, indent=2)
        raise

    now = datetime.now(timezone.utc).isoformat()
    applied_at = now if writes else apply_state.get("applied_at") or manifest.get("applied_at") or now
    result = {
        "state": "applied",
        "applied_at": applied_at,
        "last_apply_result": "applied" if writes else "already_applied",
        "applied_files": applied_paths,
    }
    manifest.update(result)
    manifest.pop("last_apply_failure", None)
    if durable:
        apply_state.update(result)
        apply_state.pop("last_apply_failure", None)
        save_apply_state()
        manifest["_pending_history_files"] = len(pending_history)
    else:
        atomic_write_json(manifest_file, _public_manifest(manifest), ensure_ascii=False, indent=2)
    return manifest


def _public_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in manifest.items() if not key.startswith("_")}
