"""Private, request-bound response receipts for a project-analysis generation."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from foundation.atomic_io import atomic_write_json
from quality_review.sync_dispatch import PendingDispatch, ReviewRecoveryError
from providers.sync_model_backend import SyncGenerationResult
from quality_review.project_analysis import ProjectAnalysisError, stable_json_sha256


class AnalysisGenerationCheckpoint:
    """Keep returned responses separate from the draft artifacts they produce.

    The caller serializes generation against the same store. Each input
    binding has a pending generation that a normal invocation can resume.
    """

    def __init__(
        self, root: Path, *, force: bool, completed_run_id: str, expected_run_id: str = "",
        retry_token: str = "",
    ):
        self.pending = root / "pending.json"
        marker = root / "dispatch.json"
        interrupted = os.path.lexists(marker)
        if retry_token and not interrupted:
            raise ReviewRecoveryError("No matching pending request. Resume without --retry-unknown.")
        state = None if force and not interrupted else self._read(self.pending)
        if state is not None and (
            not isinstance(state.get("run_id"), str)
            or not re.fullmatch(r"[a-f0-9]{32}", state["run_id"])
            or type(state.get("force")) is not bool
            or state.get("binding") != root.name
        ):
            raise ProjectAnalysisError("Project Analysis generation checkpoint has an invalid identity.")
        if expected_run_id and (state is None or state["run_id"] != expected_run_id):
            raise ProjectAnalysisError("Prepared Project Analysis drafts are missing their generation checkpoint.")
        if state is None or state["run_id"] == completed_run_id:
            if interrupted:
                raise ReviewRecoveryError("Dispatch has no pending generation. Preserve the checkpoint for inspection.")
            state = {"run_id": uuid4().hex, "force": bool(force), "binding": root.name}
            self._write(self.pending, state)
        self.run_id: str = state["run_id"]
        self.force: bool = state["force"]
        self.binding = root.name
        self.directory = root / self.run_id
        self.dispatch = PendingDispatch(marker, self.run_id, retry_token)

    @classmethod
    def resume_prepared(
        cls, reference: Path, *, completed_run_id: str,
    ) -> tuple[AnalysisGenerationCheckpoint, dict] | None:
        """Locate prepared drafts before collecting context from the live outputs."""
        entry = cls._read(reference)
        if entry is None:
            return None
        binding = entry.get("binding")
        run_id = entry.get("run_id")
        if (
            entry.get("scope") != reference.name
            or not isinstance(binding, str) or not re.fullmatch(r"[a-f0-9]{64}", binding)
            or not isinstance(run_id, str) or not re.fullmatch(r"[a-f0-9]{32}", run_id)
        ):
            raise ProjectAnalysisError("Prepared Project Analysis checkpoint reference is invalid.")
        if run_id == completed_run_id:
            return None
        root = reference.parent / binding
        if root.resolve().parent != reference.parent.resolve():
            raise ProjectAnalysisError("Prepared Project Analysis checkpoint is outside its store.")
        checkpoint = cls(
            root, force=False, completed_run_id=completed_run_id,
            expected_run_id=run_id,
        )
        prepared = checkpoint.prepared_drafts()
        if prepared is None or prepared.get("run_id") != run_id:
            raise ProjectAnalysisError("Prepared Project Analysis drafts are missing or belong to another generation.")
        return checkpoint, prepared

    @staticmethod
    def _read(path: Path) -> dict | None:
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
            payload = envelope["payload"]
            if (
                envelope["version"] != 1 or not isinstance(payload, dict)
                or envelope["sha256"] != stable_json_sha256(payload)
            ):
                raise ValueError("checkpoint digest mismatch")
            return payload
        except FileNotFoundError:
            return None
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ProjectAnalysisError("Unreadable Project Analysis generation checkpoint.") from exc

    @staticmethod
    def _write(path: Path, payload: dict) -> None:
        try:
            atomic_write_json(path, {
                "version": 1,
                "payload": payload,
                "sha256": stable_json_sha256(payload),
            })
        except (OSError, ValueError, TypeError) as exc:
            raise ProjectAnalysisError(
                "Could not save the Project Analysis checkpoint. Generation stopped."
            ) from exc

    def response(self, key: str, artifact_id: str) -> tuple[str, SyncGenerationResult] | None:
        """Recover a matching receipt before considering a new dispatch."""
        record = self._read(self.directory / f"{key}.json")
        # Even a rejected response is known if a crash left its dispatch marker.
        # Replay it through normal validation without accepting it as draft text.
        rejected = record is None and self.dispatch.matches(artifact_id)
        if rejected:
            nonce = self.dispatch.pending["nonce"]
            record = self._read(self.directory / f"{key}.invalid-{nonce}.json")
        if record is None:
            return None
        try:
            if (record["key"] != key or record["run_id"] != self.run_id
                    or not isinstance(record["receipt_id"], str) or not record["receipt_id"]):
                raise ValueError("checkpoint identity mismatch")
            result = SyncGenerationResult(**record["result"])
            if not isinstance(result.response_text, str) or (not rejected and not result.response_text.strip()):
                raise ValueError("checkpoint is missing response text")
        except (ValueError, TypeError, KeyError) as exc:
            raise ProjectAnalysisError("Invalid Project Analysis response checkpoint.") from exc
        if self.dispatch.matches(artifact_id) and self.dispatch.pending["nonce"] == record["receipt_id"]:
            self.dispatch.finish(record["receipt_id"])
        return record["receipt_id"], result

    def save_response(self, key: str, result: SyncGenerationResult, receipt_id: str) -> None:
        """Persist a returned response and its usage before validation can raise."""
        usable_text = str(result.response_text or "").strip()
        filename = f"{key}.json" if usable_text else f"{key}.invalid-{receipt_id}.json"
        self._write(self.directory / filename, {
            "run_id": self.run_id,
            "key": key,
            "receipt_id": receipt_id,
            "result": asdict(result),
        })
        self.dispatch.finish(receipt_id)

    def prepared_drafts(self) -> dict | None:
        """Read verified drafts after an interruption during their publication."""
        return self._read(self.directory / "drafts.json")

    def save_prepared_drafts(self, payload: dict, *, reference: Path) -> None:
        self._write(self.directory / "drafts.json", payload)
        self.index_prepared_drafts(reference)

    def index_prepared_drafts(self, reference: Path) -> None:
        """Make an existing draft bundle discoverable without fresh retrieval."""
        self._write(reference, {
            "scope": reference.name,
            "binding": self.binding,
            "run_id": self.run_id,
        })

    def finish(self, *, reference: Path) -> None:
        """Discard this run's private receipts once the draft manifest is saved."""
        try:
            reference.unlink(missing_ok=True)
            self.pending.unlink(missing_ok=True)
            for path in self.directory.glob("*.json"):
                path.unlink(missing_ok=True)
            if self.directory.is_dir():
                self.directory.rmdir()
            self.pending.parent.rmdir()
        except OSError:
            # The saved manifest identifies this run if cleanup is interrupted.
            pass
