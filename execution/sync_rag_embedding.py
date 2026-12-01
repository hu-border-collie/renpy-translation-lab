"""Local response receipts for synchronous RAG document embedding batches."""
from __future__ import annotations

from dataclasses import dataclass
import re
from uuid import uuid4

from context_engine.embedding_adapters import decode_embedding_receipt
from context_engine.embedding_backend import EmbeddingBackendError
from context_engine.embedding_checkpoint import EmbeddingCheckpoint
from engine_adapters.coverage import digest_json
from execution.sync_response_checkpoint import (
    SyncRequestUnknownError, SyncResponseCheckpointError, read_record, write_record,
)


@dataclass
class SyncRagRecovery:
    """Scope one explicit retry to the workflow's material and an exact dispatch."""

    scope_fingerprint: str
    retry_token: str = ''
    matched: bool = False
    attempted: bool = False

    def confirmation(self, marker):
        return digest_json([self.scope_fingerprint, marker['key'], marker['nonce']])


class SyncRagUnknownOutcome(SyncRequestUnknownError):
    """An embedding dispatch may have run without a saved response."""

    def __init__(self, confirmation_token='', *, receipt_save_failed=False):
        super().__init__('A RAG embedding batch was dispatched without a saved response. Reissuing it may incur duplicate charges.')
        self.confirmation_token = confirmation_token
        self.receipt_save_failed = receipt_save_failed


class SyncRagRetryDeferred(SyncResponseCheckpointError):
    """A confirmed retry does not authorize other embedding dispatches."""


class SyncRagStaleConfirmation(SyncResponseCheckpointError):
    """The supplied token does not match an outstanding dispatch in this scope."""


class SyncRagDispatchScopeChanged(SyncResponseCheckpointError):
    """An outstanding dispatch must be resolved using its original scope."""


class SyncRagInvalidResponse(SyncResponseCheckpointError):
    """A persisted receipt failed business validation."""

    def __init__(self, receipt_name):
        super().__init__(
            f'Saved RAG embedding response failed validation ({receipt_name}). '
            'Repeating the same update replays this response locally.'
        )
        self.receipt_name = receipt_name


class SyncRagEmbeddingCheckpoint(EmbeddingCheckpoint):
    """Retain receipts and validated vectors under the existing RAG store lock."""

    def __init__(self, path, binding, dimension, *, recovery=None, scope_dispatch=False):
        self.path = path
        self.replayed_embeddings = 0
        self.recovery = recovery
        self._dispatch_scope = recovery.scope_fingerprint if scope_dispatch else None
        self._dispatch_path = path.with_suffix('.dispatch.json')
        self._outstanding = None
        if self._dispatch_path.exists():
            marker = read_record(self._dispatch_path)
            if (not re.fullmatch(r'[0-9a-f]{64}', str(marker.get('key', '')))
                    or not re.fullmatch(r'[0-9a-f]{32}', str(marker.get('nonce', '')))):
                raise SyncResponseCheckpointError('RAG embedding dispatch marker is invalid.')
            if self._saved_response(marker['key']) is not None:
                # The process may stop between committing the receipt and retiring the marker.
                self._dispatch_path.unlink()
            else:
                self._outstanding = marker
        if scope_dispatch:
            if recovery.retry_token and (
                self._outstanding is None
                or recovery.retry_token != recovery.confirmation(self._outstanding)
                or self._outstanding.get('scope') != self._dispatch_scope
            ):
                raise SyncRagStaleConfirmation()
            if self._outstanding is not None and self._outstanding.get('scope') != self._dispatch_scope:
                raise SyncRagDispatchScopeChanged()
        super().__init__(path, binding, dimension)

    def _receipt_path(self, key):
        return self.path.with_name(f'{self.path.stem}.{key}.receipt.json')

    def _saved_response(self, key):
        path = self._receipt_path(key)
        if not path.exists():
            return None
        saved = read_record(path)
        if saved.get('key') != key or not isinstance(saved.get('response'), dict):
            raise SyncResponseCheckpointError('RAG embedding receipt binding is invalid.')
        return saved['response']

    @staticmethod
    def has_pending(path):
        return path.exists() or path.with_suffix('.dispatch.json').exists()

    @staticmethod
    def has_unpublished_responses(path):
        """Detect recovery work even when an older writer shares the vector journal."""
        return path.with_suffix('.dispatch.json').exists() or any(
            path.parent.glob(f'{path.stem}.*.receipt.json')
        )

    def require_no_dispatch(self):
        if self._outstanding is not None:
            raise SyncResponseCheckpointError('An outstanding RAG embedding dispatch has no matching pending batch.')

    def receive_batch(self, request, build_adapter, *, record_fingerprints):
        """Save safe response fields before decoding, or replay a matching receipt."""
        parts = [self.header, request.fingerprint, record_fingerprints]
        if self._dispatch_scope is not None:
            parts.append(self._dispatch_scope)
        key = digest_json(parts)
        path = self._receipt_path(key)
        response = self._saved_response(key)
        replayed = response is not None
        if not replayed:
            response = self._dispatch_batch(key, path, request, build_adapter)

        try:
            result = decode_embedding_receipt(request, response)
        except EmbeddingBackendError as exc:
            raise SyncRagInvalidResponse(path.name) from exc
        if replayed:
            self.replayed_embeddings += len(result.vectors)
        return [list(vector) for vector in result.vectors]

    def _dispatch_batch(self, key, path, request, build_adapter):
        recovery = self.recovery
        previous = self._outstanding
        if previous is not None:
            if previous['key'] != key:
                self.require_no_dispatch()
            confirmation = recovery.confirmation(previous) if recovery is not None else ''
            if recovery is None or recovery.retry_token != confirmation or recovery.attempted:
                raise SyncRagUnknownOutcome(confirmation)
            recovery.matched = True
        elif recovery is not None and recovery.retry_token:
            raise SyncRagRetryDeferred('This batch is outside the confirmed RAG embedding retry.')

        # Credential/client errors before the dispatch marker are safe to retry.
        adapter = build_adapter(single_attempt=recovery is not None)
        if recovery is not None:
            marker = {'key': key, 'nonce': uuid4().hex}
            if self._dispatch_scope is not None:
                marker['scope'] = self._dispatch_scope
            write_record(self._dispatch_path, marker)
            self._outstanding = marker
            if previous is not None:
                recovery.attempted = True
        try:
            response = adapter.receive(request)
        except Exception as exc:
            if recovery is not None:
                raise SyncRagUnknownOutcome(recovery.confirmation(marker)) from exc
            raise
        try:
            write_record(path, {'key': key, 'response': response})
        except SyncResponseCheckpointError as exc:
            if self._dispatch_scope is not None and not path.exists():
                raise SyncRagUnknownOutcome(recovery.confirmation(marker), receipt_save_failed=True) from exc
            raise
        if recovery is not None:
            self._dispatch_path.unlink()
            self._outstanding = None
        return response

    @staticmethod
    def clear_published(path):
        """Remove this scope's receipts and vector journal after store publication."""
        for receipt in path.parent.glob(f'{path.stem}.*.receipt.json'):
            receipt.unlink()
        path.unlink(missing_ok=True)
