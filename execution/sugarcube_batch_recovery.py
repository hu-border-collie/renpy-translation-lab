"""Prepare and close SugarCube Batch supplements against one parent result ledger."""

from dataclasses import replace
import json
from pathlib import Path
from uuid import uuid4

from execution import sugarcube_batch_offline
from execution.sugarcube_batch_remote import _blocked
from execution.sync_run_contracts import RUN_TERMINAL_STATES, RunStatus, build_run_id, payload_sha256
from execution.sync_run_store import SyncRunStore
from foundation import atomic_io


def _gaps(root, *, resume_sync=False):
    status = root.status(local=True)
    if not status["collection_complete"]:
        raise _blocked("Finish or collect all submitted parts before supplementing; use sugarcube-batch-collect.")
    if status["sync_in_progress"] and not resume_sync:
        raise _blocked("Resume the parent's active Sync supplement before preparing another Batch.")
    winners = {row["item_id"] for row in root.store.list_item_results()}
    return root.expected - winners


def build_retry(remote, prepare_package):
    """Freeze only uncovered targets with current project context under the parent."""
    root = remote.root
    snapshot = root.verify()
    targets = _gaps(root)
    if not targets:
        return root.status(local=True)
    if targets.intersection(root.sync_operation().get("unknown_ids", ())):
        raise _blocked("Unresolved Sync outcomes need an explicit --retry-unknown acknowledgement before dispatch.")
    package = prepare_package(snapshot, targets, root.store.run_id)
    root_directory = root.store.resolve_artifact_path("retries")
    root_directory.mkdir(exist_ok=True)
    prior = [int(path.name) for path in root_directory.iterdir() if path.name.isascii() and path.name.isdecimal()]
    number = max(prior, default=0) + 1
    path = sugarcube_batch_offline.write_offline_batch(package, root_directory / f"{number:04d}")
    return {**root.status(local=True), "status": "retry_built", "retry_number": number,
            "retry_manifest_path": str(path), "retry_package": package.summary()}


def _run_token(parent, operation_id):
    return "sugarcube-batch-" + payload_sha256([parent, operation_id])


def run_sync(remote, prepare_service, *, retry_unknown=False):
    """Start or resume a durable gap-only Sync run and admit only verified winners."""
    root = remote.root
    snapshot = root.verify()
    gaps = _gaps(root, resume_sync=True)
    marker = root.store.resolve_artifact_path("sync-operation.json")
    operation = root.sync_operation()
    active = bool(operation and not operation.get("closed"))
    if not gaps and not active:
        return root.status(local=True)
    if not active:
        ambiguous = gaps.intersection(operation.get("unknown_ids", ()))
        if ambiguous and not retry_unknown:
            raise _blocked("Sync has unknown outcomes. Inspect local status and use --retry-unknown only after accepting possible duplicate charges.")
        operation_id = uuid4().hex
        token = _run_token(root.store.run_id, operation_id)
        operation = {"parent": root.store.run_id, "run_id": build_run_id(token), "operation_id": operation_id,
                     "targets": sorted(gaps), "status": "starting", "closed": False}
    targets = set(operation["targets"])
    token = _run_token(root.store.run_id, operation["operation_id"])
    if not targets or not targets <= root.expected or operation["run_id"] != build_run_id(token):
        raise ValueError("SugarCube Sync supplement binding changed.")
    sync_root = root.store.resolve_artifact_path("sync-runs")
    store = SyncRunStore(sync_root, operation["run_id"])
    if store.db_path.is_file():
        # A crash after the parent import can leave the journal open. Terminal
        # runs can replay their frozen results, even if their items now have winners.
        status = RunStatus(store.get_run()["status"])
        terminal = status in RUN_TERMINAL_STATES
        if not terminal and not targets <= gaps:
            raise _blocked("The active Sync run overlaps previously accepted translations.")
        service, context = prepare_service(snapshot, targets, store, sync_root, not terminal)
        run = service.resume(store.run_id)
    else:
        if not targets <= gaps:
            raise _blocked("The pending Sync run overlaps previously accepted translations.")
        service, context = prepare_service(snapshot, targets, None, sync_root, True)
        if context.budget_risk and context.budget_risk["severity"] == "error":
            raise _blocked(context.budget_risk["message"], code="SYNC_RUN_BUDGET_EXHAUSTED",
                           action="configure_sugarcube_run_budget")
        atomic_io.atomic_write_json(marker, operation)
        run = service.start(context.plan_build, client_token=token)
    operation["status"] = run["run_status"]
    if RunStatus(run["run_status"]) in RUN_TERMINAL_STATES:
        live = root.verify()
        scoped = replace(live, sync=live.sync.for_targets(targets))
        winners = {row.occurrence.occurrence_id: row.translated_text
                   for row in scoped.sync.validated_winners(store)}
        receipt = root.store.resolve_artifact_path(Path("sync-results") / (store.run_id + ".jsonl"))
        rows = [{"id": item, "translation": text} for item, text in sorted(winners.items())]
        if receipt.is_file():
            if [json.loads(line) for line in receipt.read_text(encoding="utf-8").splitlines()] != rows:
                raise ValueError("Saved SugarCube Sync supplement receipt changed.")
        else:
            atomic_io.atomic_write_jsonl(receipt, rows)
        root.store.record_sync(store.run_id, targets, atomic_io.file_sha256(receipt), winners, receipt)
        operation.update(closed=True, unknown_ids=sorted(service._unknown_item_ids(store) - winners.keys()))
        root.store.publish_complete_results()
    atomic_io.atomic_write_json(marker, operation)
    return root.status(local=True)
