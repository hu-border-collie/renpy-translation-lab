"""Offline manual revisions layered over immutable SugarCube provider results."""

from hashlib import sha256
import json
from pathlib import Path

from execution.sync_run_contracts import RunStatus, payload_sha256, utcnow_iso
from foundation import atomic_io


ARTIFACT = "sugarcube_revisions"
_VERSION = 1


def revision_digest(store):
    """Return the current committed revision generation for writeback binding."""
    artifact = store.get_artifact(kind=ARTIFACT)
    return artifact["sha256"] if artifact else None


def _history(store):
    artifact = store.get_artifact(kind=ARTIFACT)
    if artifact is None:
        return {}, None
    path = store.resolve_artifact_path(artifact["relative_path"])
    if artifact["schema_version"] != _VERSION or not path.is_file():
        raise ValueError("SugarCube revision history is missing or unsupported.")
    data = path.read_bytes()
    if sha256(data).hexdigest() != artifact["sha256"]:
        raise ValueError("SugarCube revision history changed.")
    payload = json.loads(data)
    if payload["schema_version"] != _VERSION or payload["run_id"] != store.run_id:
        raise ValueError("SugarCube revision history belongs to another run or schema.")
    return payload["revisions"], artifact["sha256"]


def _effective(snapshot, store, *, require_complete=False):
    history, digest = _history(store)
    originals = snapshot.sync.stored_translations(
        store, require_complete=require_complete, allow_output_change=True,
    )
    translations = originals.copy()
    for item, revisions in history.items():
        for revision in revisions:
            if translations.get(item) != revision["before"]:
                raise ValueError("SugarCube revision history no longer matches the stored translation.")
            translations[item] = revision["after"]
    return translations, history, digest


def validated_results(snapshot, store):
    """Validate the full effective translation set used by check and apply."""
    if store.get_run()["status"] != RunStatus.COMPLETED.value:
        raise ValueError("sugarcube.sync.run_incomplete")
    translations, _, digest = _effective(snapshot, store, require_complete=True)
    return snapshot.sync.validate_stored_translations(translations), digest


def query(snapshot, store, *, passage="", candidate_id="", source_contains="", translation_contains=""):
    """Find stored translations in source order using conjunctive, literal filters."""
    translations, by_candidate, _ = _effective(snapshot, store)
    rows = []
    occurrences = sorted(snapshot.sync.occurrences.values(), key=lambda row: row.locator.locator["start"])
    for occurrence in occurrences:
        item = occurrence.candidate_id
        if item not in translations or (candidate_id and item != candidate_id):
            continue
        locator = occurrence.locator.locator
        if passage and passage not in (locator["passage_id"], locator["passage_name"]):
            continue
        source = occurrence.unit.text
        translation = translations[item]
        if source_contains not in source or translation_contains not in translation:
            continue
        history = by_candidate.get(item, [])
        rows.append({
            "candidate_id": item, "passage": locator["passage_name"], "passage_id": locator["passage_id"],
            "source_text": source, "translated_text": translation,
            "revision_source": "manual" if history else "original", "revision_history": history,
        })
    return rows


def _unique_patch_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"Duplicate key {key!r} in a revision object.")
        fields[key] = value
    return fields


def read_patch(path):
    """Load a UTF-8 JSON array or a JSONL file containing revision objects."""
    path = Path(path)
    data = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        entries = []
        for number, line in enumerate(data.split("\n"), 1):
            if line.strip():
                try:
                    entries.append(json.loads(line, object_pairs_hook=_unique_patch_fields))
                except ValueError as exc:
                    raise ValueError(f"Invalid SugarCube JSONL patch at line {number}: {exc}") from exc
        return entries
    if path.suffix.lower() != ".json":
        raise ValueError("SugarCube revision patch must be a .json or .jsonl file.")
    try:
        payload = json.loads(data, object_pairs_hook=_unique_patch_fields)
    except ValueError as exc:
        raise ValueError(f"Invalid SugarCube JSON patch: {exc}") from exc
    if not isinstance(payload, list):
        raise ValueError("SugarCube JSON revision patch must be an array.")
    return payload


def revise(snapshot, store, entries, *, dry_run=False):
    """Validate a whole patch, then atomically commit its manual revision history.

    The caller holds the same operation lock as check and apply. The database
    artifact row is the commit point and references an already durable file.
    """
    if not entries:
        raise ValueError("SugarCube revision patch is empty.")
    translations, history, _ = _effective(snapshot, store)
    inventory = snapshot.inventory.by_id()
    changes, seen = [], set()
    timestamp = utcnow_iso()
    for index, entry in enumerate(entries, 1):
        if not isinstance(entry, dict) or entry.keys() - {"candidate_id", "translated_text", "reason"}:
            raise ValueError(f"Invalid SugarCube revision object at entry {index}.")
        item, after, reason = entry.get("candidate_id"), entry.get("translated_text"), entry.get("reason", "")
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Missing or invalid candidate_id at entry {index}.")
        if item in seen:
            raise ValueError(f"Duplicate SugarCube candidate_id: {item}")
        seen.add(item)
        if not isinstance(after, str) or not after.strip() or not isinstance(reason, str):
            raise ValueError(f"Expected nonempty translated_text and an optional string reason for {item}.")
        after.encode("utf-8")
        reason.encode("utf-8")
        candidate = inventory.get(item)
        if candidate is None:
            raise ValueError(f"Unknown SugarCube candidate_id: {item}")
        if candidate.classification != "translatable" or item not in snapshot.sync.occurrences:
            raise ValueError(f"SugarCube candidate is excluded or unsupported in this scope: {item}")
        if item not in translations:
            raise ValueError(f"SugarCube candidate has no stored translation: {item}")
        before = translations[item]
        if after != before:
            changes.append({
                "candidate_id": item, "before": before, "after": after, "source": "manual",
                "reason": reason, "timestamp": timestamp,
            })
    if changes and not dry_run:
        for change in changes:
            history.setdefault(change["candidate_id"], []).append(change)
        payload = {"schema_version": _VERSION, "run_id": store.run_id, "revisions": history}
        path = store.resolve_artifact_path(f"sugarcube_revisions/{payload_sha256(payload)}.json")
        atomic_io.atomic_write_json(path, payload)
        store.put_artifact(kind=ARTIFACT, relative_path=path.relative_to(store.run_dir.resolve()).as_posix(),
                           sha256_digest=atomic_io.file_sha256(path), schema_version=_VERSION)
    return changes
