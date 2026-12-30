"""Keep warning decisions separate from the byte-bound Durable Sync check."""

import json
from pathlib import Path

from foundation.atomic_io import atomic_write_json, file_sha256
from quality_review import translation_quality as quality


FILENAME = "quality_acknowledgements.json"


class DurableQualityFindingsMismatchError(ValueError):
    """Raised when Durable Sync quality findings no longer match the checked digest."""


def _warning_digests(findings, ids):
    # A finding ID describes the location and evidence, not the entire translation.
    selected = set(ids) & quality.warning_finding_ids(findings)
    return {
        row["finding_id"]: quality.findings_digest([row])
        for row in findings if row["finding_id"] in selected
    }


def save(manifest_path, findings, ids):
    """Persist only warning identities under the run's writeback lock, including revocation."""
    directory = Path(manifest_path).parent
    atomic_write_json(directory / FILENAME, {
        "run_id": directory.name,
        "warnings": _warning_digests(findings, ids),
    })


def migrate_inline_decisions(directory):
    """Capture pre-sidecar decisions before a recheck replaces the old report."""
    path = directory / "check_manifest.json"
    if not path.is_file() or (directory / FILENAME).exists():
        return
    try:
        previous = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(previous, dict) or not previous.get("durable_sync"):
            return
        ids = previous.get("quality_acknowledged_finding_ids")
        if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
            return
        source = previous.get("durable_sync_source")
        if not isinstance(source, dict) or source.get("run_id") != directory.name:
            return
        findings = quality.load_findings(directory / "quality_findings.jsonl", strict=True)
    except (OSError, ValueError):
        # A corrupt previous report must not prevent a fresh check.
        return
    save(path, findings, ids)


def restore(manifest, manifest_path, *, rechecked_findings=None):
    """Project still-matching decisions onto a copy, never granting writeback authority."""
    if not manifest.get("durable_sync"):
        return manifest
    path = Path(manifest_path)
    if path.name != "check_manifest.json":
        return manifest
    receipt = path.with_name(FILENAME)
    if not receipt.is_file():
        return manifest
    invalid_receipt = False
    try:
        data = json.loads(receipt.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
        invalid_receipt = True
    saved = {}
    if (isinstance(data, dict) and data.get("run_id") == path.parent.name
            and isinstance(data.get("warnings"), dict)):
        saved = data["warnings"]
    else:
        invalid_receipt = True
    if rechecked_findings is None:
        summary = manifest.get("last_check_summary") or {}
        report = path.with_name("quality_findings.jsonl")
        if not summary or not report.is_file():
            return manifest
        expected = summary.get("quality_findings_sha256")
        if expected and file_sha256(report) != expected:
            raise DurableQualityFindingsMismatchError(
                "Durable Sync quality findings changed. Run check again."
            )
        findings = quality.load_findings(report, strict=True)
    else:
        findings = rechecked_findings
    current = _warning_digests(findings, saved)
    ids = sorted(key for key, digest in current.items() if saved[key] == digest)
    if rechecked_findings is not None and (len(ids) != len(saved) or invalid_receipt):
        save(path, findings, ids)
    gate = quality.summarize_quality_gate(findings, acknowledged_ids=ids)
    return quality.update_manifest_quality_gate(
        {**manifest, "quality_acknowledged_finding_ids": ids}, gate
    )
