"""Protect one outstanding call under the campaign or analysis store lock."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

from engine_adapters.coverage import digest_json
from execution.sync_response_checkpoint import (
    SyncResponseCheckpointError, read_record, write_record,
)


class ReviewRecoveryError(ValueError):
    """A stale confirmation or changed checkpoint must never authorize a call."""

    def __init__(self, message: str, *, token: str = ""):
        super().__init__(message)
        self.confirmation_token = token


class PendingDispatch:
    """Pair a single-use dispatch nonce with the workflow's existing receipt.

    Only digests and a nonce go in the marker. A crash between committing the
    receipt and removing the marker is recovered by matching the receipt first.
    """

    def __init__(self, path: Path, scope: str, retry_token: str):
        self.path = path
        self.scope = digest_json([str(path.resolve()), scope])
        self.retry_token = retry_token
        self.pending: dict[str, Any] | None = None
        if os.path.lexists(path):
            try:
                if path.is_symlink():
                    raise ValueError
                record = read_record(path)
                if (record.get("scope") != self.scope
                        or not re.fullmatch("[a-f0-9]{32}", str(record.get("nonce")))
                        or not all(re.fullmatch("[a-f0-9]{64}", str(record.get(k)))
                                   for k in ("key", "request"))):
                    raise ValueError
            except (ValueError, OSError) as exc:
                raise ReviewRecoveryError("Invalid or mismatched dispatch checkpoint. Preserve it for inspection.") from exc
            self.pending = record
        if retry_token and (not self.pending or retry_token != digest_json(self.pending)):
            raise ReviewRecoveryError("Stale retry confirmation. Resume without --retry-unknown to check current state.")

    @property
    def pending_nonce(self) -> str:
        return str(self.pending["nonce"]) if self.pending else ""

    def matches(self, key: str) -> bool:
        return bool(self.pending and self.pending["key"] == digest_json(key))

    def begin(self, key: str, request: object) -> str:
        """Replace the old nonce before every dispatch, including confirmed retries."""
        record = dict(scope=self.scope, key=digest_json(key), request=digest_json(request), nonce=uuid4().hex)
        if self.pending:
            if not self.matches(key) or self.pending["request"] != record["request"]:
                raise ReviewRecoveryError("Pending request changed. Restore the original inputs before retrying.")
            if not self.retry_token:
                token = digest_json(self.pending)
                raise ReviewRecoveryError(
                    f"Request {record['key'][:12]} outcome unknown. Retrying may duplicate charges. "
                    f"Only after verification, repeat with --retry-unknown {token}", token=token,
                )
        try:
            write_record(self.path, record)
        except SyncResponseCheckpointError as exc:
            raise ReviewRecoveryError("Could not save dispatch checkpoint. No request sent.") from exc
        self.pending = record
        self.retry_token = ""
        return record["nonce"]

    def finish(self, nonce: str) -> None:
        """Clear the marker only after its corresponding result is durable."""
        if self.retry_token or not self.pending or self.pending["nonce"] != nonce:
            raise ReviewRecoveryError("Dispatch and receipt do not match or the request already returned.")
        self.path.unlink()
        self.pending = None

    def require_resolved(self) -> None:
        if self.pending:
            raise ReviewRecoveryError("Outstanding dispatch not found in this plan. Restore the original inputs.")
