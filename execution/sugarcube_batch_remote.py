"""Remote lifecycle for immutable SugarCube Batch shards and one parent export."""

from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from execution import batch_submit_recovery as journal, sugarcube_batch_offline, sugarcube_product
from execution.sugarcube_batch_store import BatchResultStore
from execution.sync_request import extract_finish_reason, extract_text_from_response_payload
from foundation import atomic_io, cli_contract
from quality_review import translation_core


SUCCEEDED = frozenset({"JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"})
TERMINAL = SUCCEEDED | {"JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _blocked(message, *, code="SUGARCUBE_BATCH_BLOCKED", action="inspect_sugarcube_batch_status"):
    return cli_contract.MachineContractError(
        message, code_name=code, suggested_action=action, semantic_exit_code=cli_contract.EXIT_BLOCKED,
    )


def _remote_call(operation, call, **kwargs):
    try:
        return call(**kwargs)
    except Exception as exc:
        code = getattr(exc, "code", None)
        detail = f" (HTTP {code})" if isinstance(code, int) else ""
        raise _blocked(f"Gemini {operation} did not complete{detail}. Try again.",
                       code="SUGARCUBE_BATCH_REMOTE_ERROR", action="retry_command") from exc


def package_target(target):
    """Recognize an explicitly selected SugarCube parent package."""
    if not target:
        return None
    path = Path(target).expanduser().resolve()
    if path.is_dir():
        path = path / sugarcube_batch_offline.MANIFEST_NAME
    try:
        manifest = _read(path)
    except (OSError, ValueError):
        return None
    return path if isinstance(manifest, dict) and manifest.get("kind") == sugarcube_batch_offline.MANIFEST_KIND else None


def _response_items(row, expected, sync):
    status = row.get("status")
    response = row.get("response")
    if row.get("error") or (status and (not isinstance(status, dict) or status.get("code") != 0)):
        return {}, "remote_request_failed"
    if not isinstance(response, dict) or extract_finish_reason(response) not in ("", "STOP"):
        return {}, "invalid_provider_response"
    try:
        payload = json.loads(extract_text_from_response_payload(response))
    except (TypeError, ValueError):
        return {}, "invalid_provider_response"
    report = translation_core.validate_model_response(
        payload, expected_units=[{"id": item} for item in expected], allow_legacy=False,
    )
    if any(issue.reason_code in {translation_core.CONTRACT_UNKNOWN_ID, translation_core.CONTRACT_DUPLICATE_ID}
           for issue in report.issues):
        return {}, "unexpected_or_duplicate_target_id"
    return {item["id"]: item["translation"] for item in report.items
            if sync.adapter.validate_translation(
                sync.occurrences[item["id"]], item["translation"],
            ).status == "pass"}, "missing_or_invalid_translation"


def validate_part_results(raw, part, sync):
    """Accept only uniquely keyed rows and targets belonging to that request."""
    bindings = {request["key"]: request["expected_ids"] for request in part["requests"]}
    rows, counts = {}, Counter()
    for line in raw.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            counts["invalid_jsonl_row"] += 1
            continue
        key = row.get("key") if isinstance(row, dict) else None
        if not isinstance(key, str) or key not in bindings:
            counts["unknown_request_key"] += 1
            continue
        if key in rows:
            rows[key] = None
            counts["duplicate_request_key"] += 1
        else:
            rows[key] = row
    accepted, unresolved = {}, []
    for key, expected in bindings.items():
        row = rows.get(key)
        if row is None:
            code = "duplicate_request_key" if key in rows else "missing_request_key"
            result = {}
        else:
            result, code = _response_items(row, expected, sync)
        accepted.update(result)
        missing = [item for item in expected if item not in result]
        if missing:
            unresolved.append({"key": key, "expected_ids": missing, "reason": code})
    return accepted, unresolved, dict(counts)


class RemoteBatch:
    """Keep mutable provider state beside the immutable package and bind its writes."""

    def __init__(self, path, load_snapshot, transport, *, output_lock_dir, parent=None):
        self.path = Path(path).resolve()
        self.manifest = sugarcube_batch_offline.read_manifest(self.path)
        self.load_snapshot = load_snapshot
        self.transport = transport
        self.profile = self.manifest["plan"]["model_profile_snapshot"]
        self.state_dir = (self.path.parent / "batch-state").resolve()
        self.parent = None
        self.retry_number = None
        self.expected = {item for part in self.manifest["parts"] for request in part["requests"]
                         for item in request["expected_ids"]}
        if self.manifest.get("retry_of"):
            directory = self.path.parent
            if (len(directory.parents) < 3 or not directory.name.isascii() or not directory.name.isdecimal()
                    or directory.parent.name != "retries" or directory.parents[1].name != "batch-state"
                    or self.path.name != sugarcube_batch_offline.MANIFEST_NAME):
                raise ValueError("Open the SugarCube retry in its original parent package directory.")
            parent_path = directory.parents[2] / sugarcube_batch_offline.MANIFEST_NAME
            if parent is None:
                parent_manifest = sugarcube_batch_offline.read_manifest(parent_path)
                if parent_manifest.get("retry_of"):
                    raise ValueError("SugarCube retries must belong directly to the original parent package.")
                parent = RemoteBatch(parent_path, load_snapshot, transport, output_lock_dir=output_lock_dir)
            if (parent.path != parent_path or parent.store.run_id != self.manifest["retry_of"]
                    or not self.expected <= parent.expected):
                raise ValueError("SugarCube Batch retry does not match the original parent package.")
            self.parent, self.retry_number = parent, int(directory.name)
        self.store = self.parent.store if self.parent else BatchResultStore(
            self.manifest, self.state_dir, output_lock_dir=output_lock_dir,
        )

    @property
    def root(self):
        return self.parent or self

    def retries(self):
        return [RemoteBatch(path, self.load_snapshot, self.transport, output_lock_dir=self.store.output_lock_dir,
                            parent=self.root)
                for path in sorted(self.store.resolve_artifact_path("retries").glob("*/manifest.json"))]

    def _receipt(self, part):
        if self.parent:
            return f"retry/{self.path.parent.name}/{self.manifest['manifest_sha256']}/{part['file']}"
        return part["file"]

    def _is_collected(self, part, receipts):
        return self._receipt(part) in receipts[int(bool(self.parent))]

    def lock(self):
        return atomic_io.exclusive_file_lock(self.store.resolve_artifact_path("operation.lock"), timeout=0.1)

    def verify(self):
        snapshot = self.parent.verify() if self.parent else self.load_snapshot()
        self._verify_against(snapshot)
        return snapshot

    def _verify_against(self, snapshot):
        verified = sugarcube_batch_offline.verify_offline_batch(
            self.path, snapshot, retry_of=self.parent.store.run_id if self.parent else None,
        )
        if verified != self.manifest or snapshot.relocation_error:
            raise ValueError(snapshot.relocation_error or "SugarCube Batch package changed; reopen the package.")
        if snapshot.settings.output_html.is_relative_to(self.store.run_dir):
            raise ValueError("SugarCube output_html overlaps the Batch state directory.")

    def _part(self, number):
        if number is None or not 1 <= number <= len(self.manifest["parts"]):
            raise _blocked(f"Select --part 1 through {len(self.manifest['parts'])}.")
        return self.manifest["parts"][number - 1]

    def _state(self, part):
        directory = (self.state_dir / Path(part["file"]).stem).resolve()
        if not directory.is_relative_to(self.store.run_dir):
            raise ValueError("SugarCube Batch remote state is outside its parent package.")
        state_path = directory / "remote.json"
        identity = {
            "manifest_sha256": self.manifest["manifest_sha256"],
            "part_sha256": part["sha256"],
            "batch_model": self.profile["model"],
        }
        state = _read(state_path) if state_path.is_file() else identity.copy()
        if any(state.get(key) != value for key, value in identity.items()):
            raise ValueError("SugarCube Batch remote state belongs to a different package or part.")
        if state.get("submit_attempt_id") and not state.get("uploaded_file_name"):
            for entry in reversed(journal.read_submit_journal_entries(str(directory))):
                if (entry.get("event") == journal.EVENT_UPLOAD_COMPLETED
                        and entry.get("submit_attempt_id") == state["submit_attempt_id"]
                        and entry.get("request_checksum") == part["sha256"]):
                    state.update(uploaded_file_name=entry["uploaded_file_name"], submit_state=journal.SUBMIT_STATE_UPLOADED)
                    break
        return {**state, "_package_dir": str(directory), "_manifest_path": str(state_path),
                "input_jsonl_path": str(self.path.parent / part["file"])}

    @staticmethod
    def _save(state):
        atomic_io.atomic_write_json(state["_manifest_path"], {
            k: v for k, v in state.items() if not k.startswith("_") and k != "input_jsonl_path"
        })

    def _client(self, state):
        client, credential_digest = self.transport.client(self.profile, state.get("credential_sha256"))
        state["credential_sha256"] = credential_digest
        return client

    def submit(self, number, *, resume=False, max_cost=None):
        """Submit at most one active part, with a durable marker before job creation."""
        part = self._part(number)
        snapshot = self.verify()
        if snapshot.settings.output_html.exists():
            raise _blocked("SugarCube output already exists; choose a new output before submitting.")
        state = self._state(part)
        directory = state["_package_dir"]
        if state.get("job_name"):
            return self.status(local=True)
        if self._is_collected(part, self.store.receipts()):
            raise _blocked("This part was closed without a job. Prepare a retry from the remaining gaps.")
        winners = {row["item_id"] for row in self.store.list_item_results()}
        if any(winners.intersection(req["expected_ids"]) for req in part["requests"]):
            raise _blocked("This part overlaps existing winners. Build a new package from the remaining gaps.")
        pending = journal.get_uncertain_submit_state(state, package_dir=directory)
        if state.get("create_pending") or (pending and pending["kind"] == "job_created_uncommitted"):
            raise _blocked("The job create outcome is uncertain. Run recover-submit for this part.")
        if state.get("uploaded_file_name") and not resume:
            raise _blocked("An upload is saved. Run submit --resume for this part.")
        for other in self.manifest["parts"]:
            if other is part:
                continue
            other_state = self._state(other)
            if (other_state.get("create_pending") or
                    (other_state.get("job_name") and other_state.get("job_state") not in TERMINAL)):
                raise _blocked("Another part is active or awaiting recovery. Refresh its status first.")
        self.transport.check_cost(part, self.profile["model"], max_cost)
        client = self._client(state)
        Path(directory).mkdir(parents=True, exist_ok=True)
        if not state.get("uploaded_file_name"):
            state["display_name"] = f"sc-{self.manifest['manifest_sha256'][:12]}-{number}-{journal.new_submit_attempt_id()}"
            journal.begin_submit_attempt(state, package_dir=directory)
            if state["request_checksum"] != part["sha256"]:
                raise ValueError("SugarCube Batch JSONL changed before upload.")
            self._save(state)
            with TemporaryDirectory(dir=directory) as staging:
                staged = Path(staging) / part["file"]
                raw = Path(state["input_jsonl_path"]).read_bytes()
                if sha256(raw).hexdigest() != part["sha256"]:
                    raise ValueError("SugarCube Batch JSONL changed before upload.")
                staged.write_bytes(raw)
                uploaded = _remote_call("file upload", self.transport.upload, client=client,
                                        path=str(staged), display_name=state["display_name"])
            if not uploaded:
                raise _blocked("Gemini upload did not return a file name.")
            journal.record_upload_completed(state, package_dir=directory, uploaded_file_name=uploaded)
            self._save(state)
        # An upload may outlive the source, its review or another export.
        if self.verify().settings.output_html.exists():
            raise _blocked("SugarCube output appeared while uploading. Job creation stopped.")
        state["create_pending"] = True
        self._save(state)
        try:
            job = client.batches.create(model=state["batch_model"], src=state["uploaded_file_name"],
                                        config={"display_name": state["display_name"]})
        except Exception as exc:
            if self.transport.create_rejected(exc):
                state["create_pending"] = False
                self._save(state)
                raise _blocked(f"Gemini rejected job creation (HTTP {exc.code}). Fix the cause and use submit --resume.") from exc
            raise _blocked("Gemini job receipt unavailable. Run recover-submit before submitting again.") from exc
        if not getattr(job, "name", None):
            raise _blocked("Gemini job receipt has no ID. Run recover-submit for this part.")
        self._commit_job(state, job.name, self.transport.state_name(job.state))
        return self.status(local=True)

    def _commit_job(self, state, name, job_state):
        directory = state["_package_dir"]
        journal.record_job_created(state, package_dir=directory, job_name=name, job_state=job_state,
                                   uploaded_file_name=state["uploaded_file_name"])
        state.update(job_name=name, job_state=job_state, create_pending=False,
                     submitted_at=datetime.now().isoformat(timespec="seconds"))
        self._save(state)
        journal.record_manifest_committed(state, package_dir=directory)
        self._save(state)

    def _matches_upload(self, job, state):
        model = getattr(job, "model", None)
        source_file = getattr(getattr(job, "src", None), "file_name", None)
        return (getattr(job, "display_name", None) == state["display_name"]
                and (not model or model.removeprefix("models/") == state["batch_model"].removeprefix("models/"))
                and (not source_file or source_file == state["uploaded_file_name"]))

    def recover(self, number, *, verify_remote=True):
        """Recover a known receipt or discover the unique job after a lost reply."""
        state = self._state(self._part(number))
        if state.get("job_name"):
            return self.status(local=True)
        entries = journal.read_submit_journal_entries(state["_package_dir"])
        pending = journal.find_uncommitted_job_created(entries, state)
        if pending and all(pending.get(field) == state.get(field) for field in (
            "request_checksum", "uploaded_file_name", "display_name", "submit_attempt_id",
        )):
            name, job_state = pending["job_name"], pending["job_state"]
            if verify_remote:
                job = _remote_call("job lookup", self._client(state).batches.get, name=name)
                job_state = self.transport.state_name(job.state)
        elif state.get("create_pending") and verify_remote:
            client = self._client(state)
            # Consume every page inside the error handler. A partial list does
            # not prove that the matching receipt is unique.
            matches = _remote_call("job listing", lambda: [job for job in client.batches.list()
                                   if self._matches_upload(job, state)])
            if len(matches) != 1 or not getattr(matches[0], "name", None):
                raise _blocked("Gemini has no unique matching job yet. Recheck with recover-submit; creation stays blocked.")
            name, job_state = matches[0].name, self.transport.state_name(matches[0].state)
        else:
            raise _blocked("No recoverable job receipt. Use remote verification if the outcome is uncertain.")
        self._commit_job(state, name, job_state)
        return self.status(local=True)

    def _poll(self, state, client):
        job = _remote_call("job lookup", client.batches.get, name=state["job_name"])
        if (getattr(job, "name", None) != state["job_name"]
                or (getattr(job, "display_name", None) and not self._matches_upload(job, state))):
            raise _blocked("Gemini returned a job that does not match this part's submitted receipt.")
        state["job_state"] = self.transport.state_name(job.state)
        state["result_file_name"] = getattr(getattr(job, "dest", None), "file_name", None)
        state["last_status_checked_at"] = datetime.now().isoformat(timespec="seconds")
        state["batch_stats"] = self.transport.status_snapshot(state, job)
        self._save(state)

    def status(self, *, local, number=None):
        """Return parent coverage and per-part state, optionally polling one or all jobs."""
        receipts = self.store.receipts()
        parts = self._part_status(local=local, number=number, receipts=receipts)
        root = self.root
        original_parts = parts if not self.parent else root._part_status(local=True, number=None, receipts=receipts)
        retries = [{"retry": retry.retry_number, "manifest_path": str(retry.path),
                    "parts": parts if retry.path == self.path else retry._part_status(
                        local=True, number=None, receipts=receipts,
                    )} for retry in root.retries()]
        winners = {row["item_id"] for row in self.store.list_item_results()}
        accepted = len(winners & self.store.expected)
        operation = root.sync_operation()
        collected = all(part["collected"] for part in original_parts) and all(
            part["collected"] for retry in retries for part in retry["parts"]
        )
        return {
            "status": "complete" if winners and winners == self.store.expected else "incomplete",
            "manifest_path": str(self.path), "parent_manifest_path": str(root.path), "parts": parts,
            "valid_items": accepted, "expected_items": len(self.store.expected),
            "unresolved_items": len(self.store.expected) - accepted, "retry_packages": retries,
            "collection_complete": collected, "sync_run_id": operation.get("run_id"),
            "sync_run_status": operation.get("status"), "sync_in_progress": bool(operation and not operation.get("closed")),
            "sync_unknown_items": len(operation.get("unknown_ids", [])),
        }

    def sync_operation(self):
        path = self.store.resolve_artifact_path("sync-operation.json")
        operation = _read(path) if path.is_file() else {}
        if operation and operation.get("parent") != self.store.run_id:
            raise ValueError("SugarCube Sync supplement does not belong to this parent package.")
        return operation

    def _part_status(self, *, local, number, receipts):
        if number is not None:
            self._part(number)
        parts = []
        for ordinal, part in enumerate(self.manifest["parts"], start=1):
            state = self._state(part)
            if not local and number in (None, ordinal) and state.get("job_name"):
                self._poll(state, self._client(state))
            directory = Path(state["_package_dir"])
            report_path = directory / "unresolved.json"
            report = _read(report_path) if report_path.is_file() else {}
            parts.append({
                "part": ordinal, "file": part["file"], "request_count": part["request_count"],
                "estimated_enqueued_tokens": part["estimated_enqueued_tokens"],
                "job_name": state.get("job_name"), "job_state": state.get("job_state", "not_submitted"),
                "batch_stats": state.get("batch_stats", {}),
                "last_status_checked_at": state.get("last_status_checked_at"),
                "recovery_required": bool(state.get("create_pending")),
                "upload_saved": bool(state.get("uploaded_file_name")),
                "raw_sha256": state.get("result_jsonl_sha256"),
                "collected": self._is_collected(part, receipts),
                "accepted_items": report.get("accepted_items"),
                "unresolved_items": report.get("unresolved_items"),
                "unresolved_path": str(report_path) if report else None,
            })
        return parts

    def collect(self, *, skip_unsubmitted=False):
        """Recover submitted receipts and collect terminal results before generating gaps."""
        root = self.root
        snapshot = root.verify()
        receipts = root.store.receipts()
        for package in (root, *root.retries()):
            if package.parent:
                package._verify_against(snapshot)
            for number, part in enumerate(package.manifest["parts"], start=1):
                if package._is_collected(part, receipts):
                    continue
                state = package._state(part)
                if state.get("create_pending") and not state.get("job_name"):
                    package.recover(number)
                    state = package._state(part)
                if state.get("job_name"):
                    package._download_part(part, state, snapshot=snapshot, allow_pending=True)
                elif skip_unsubmitted:
                    missing = package._missing_requests(part, "unsubmitted_skipped")
                    package._record_part_results(part, state, None, {}, missing, {})
        root.store.publish_complete_results()
        return root.status(local=True)

    def download(self, number):
        """Checkpoint provider bytes, import usage once and commit only validated winners."""
        part = self._part(number)
        self.verify()
        state = self._state(part)
        if not state.get("job_name"):
            raise _blocked("Submit or recover this part before downloading.")
        if self._is_collected(part, self.store.receipts()) and not state.get("result_jsonl_sha256"):
            return self.status(local=True)
        self._download_part(part, state)
        self.store.publish_complete_results()
        return self.status(local=True)

    def _download_part(self, part, state, *, snapshot=None, allow_pending=False):
        raw_path = Path(state["_package_dir"]) / "results.jsonl"
        digest = state.get("result_jsonl_sha256")
        sidecar = raw_path.with_suffix(".jsonl.sha256")
        if not digest and state.get("result_file_name") and sidecar.is_file() and raw_path.is_file():
            checkpoint = sidecar.read_text(encoding="ascii").strip()
            if atomic_io.file_sha256(raw_path) == checkpoint:
                digest = checkpoint
                state["result_jsonl_sha256"] = digest
                self._save(state)
        if digest:
            if not raw_path.is_file() or atomic_io.file_sha256(raw_path) != digest:
                raise _blocked("Saved SugarCube Batch raw result changed; restore the original results file.")
        else:
            client = self._client(state)
            try:
                self._poll(state, client)
            except cli_contract.MachineContractError as exc:
                if not (state.get("job_state") in TERMINAL and self.transport.file_unavailable(exc.__cause__)):
                    raise
            if state["job_state"] not in TERMINAL:
                if allow_pending:
                    return
                raise _blocked(f"Gemini job is still pending: {state['job_state']}.")
            if state.get("result_file_name"):
                try:
                    digest = _remote_call("file download", self.transport.download, client=client,
                                          remote_file=state["result_file_name"], path=raw_path)
                except cli_contract.MachineContractError as exc:
                    if not self.transport.file_unavailable(exc.__cause__):
                        raise
                    state["result_file_unavailable"] = True
                if digest:
                    state["result_jsonl_sha256"] = digest
                self._save(state)
            elif state["job_state"] in SUCCEEDED:
                raise _blocked("Gemini reports success but has not returned a result file.")
        snapshot = snapshot or self.verify()
        snapshot.sync._live_documents()
        if digest:
            raw = raw_path.read_bytes()
            if sha256(raw).hexdigest() != digest:
                raise _blocked("Saved SugarCube Batch raw result changed during import.")
            self.transport.import_usage(state, raw_path, snapshot.settings.root)
            accepted, unresolved, diagnostics = validate_part_results(raw, part, snapshot.sync)
        else:
            accepted, diagnostics = {}, {}
            reason = "result_file_unavailable" if state.get("result_file_unavailable") else state["job_state"]
            unresolved = self._missing_requests(part, reason)
        self._record_part_results(part, state, digest, accepted, unresolved, diagnostics)

    @staticmethod
    def _missing_requests(part, reason):
        return [{"key": req["key"], "expected_ids": req["expected_ids"], "reason": reason}
                for req in part["requests"]]

    def _record_part_results(self, part, state, digest, accepted, unresolved, diagnostics):
        raw_path = Path(state["_package_dir"]) / "results.jsonl"
        self.store.record_part(part, digest, accepted, receipt=self._receipt(part) if self.parent else None,
                               raw_path=raw_path if self.parent and digest else None)
        atomic_io.atomic_write_json(Path(state["_package_dir"]) / "unresolved.json", {
            "raw_sha256": digest, "accepted_items": len(accepted), "diagnostics": diagnostics,
            "unresolved_items": sum(len(row["expected_ids"]) for row in unresolved), "requests": unresolved,
        })

    def check(self, **options):
        """Use the same bound preview and quality gate as a durable SugarCube run."""
        self.store.publish_complete_results()
        return sugarcube_product.check_run(self.store, self.root.verify_lineage, **options)

    def apply(self, **options):
        return sugarcube_product.apply_run(self.store, self.root.verify_lineage, **options)

    def verify_lineage(self):
        snapshot = self.verify()
        for retry in self.retries():
            retry._verify_against(snapshot)
        return snapshot
