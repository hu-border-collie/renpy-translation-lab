"""Local response receipts for Ren'Py Sync RAG document batches."""
from __future__ import annotations

from context_engine.embedding_adapters import decode_embedding_receipt
from context_engine.embedding_backend import EmbeddingBackendError
from context_engine.embedding_checkpoint import EmbeddingCheckpoint
from engine_adapters.coverage import digest_json
from execution.sync_response_checkpoint import SyncResponseCheckpointError, read_record, write_record


class SyncRagEmbeddingCheckpoint(EmbeddingCheckpoint):
    """Retain receipts and validated vectors under the existing RAG store lock."""

    def __init__(self, path, binding, dimension):
        super().__init__(path, binding, dimension)
        self.replayed_embeddings = 0

    def receive_batch(self, request, dispatch, *, record_fingerprints):
        """Save safe response fields before decoding, or replay a matching receipt."""
        key = digest_json([self.header, request.fingerprint, record_fingerprints])
        path = self.path.with_name(f'{self.path.stem}.{key}.receipt.json')
        replayed = path.exists()
        if replayed:
            saved = read_record(path)
            if saved.get('key') != key or not isinstance(saved.get('response'), dict):
                raise SyncResponseCheckpointError('Sync RAG embedding receipt binding is invalid.')
            response = saved['response']
        else:
            response = dispatch()
            write_record(path, {'key': key, 'response': response})

        try:
            result = decode_embedding_receipt(request, response)
        except EmbeddingBackendError as exc:
            raise SyncResponseCheckpointError(
                f'Saved Sync RAG embedding response failed validation ({path.name}). '
                'Repeating the same update replays this response locally.'
            ) from exc
        if replayed:
            self.replayed_embeddings += len(result.vectors)
        return [list(vector) for vector in result.vectors]

    @staticmethod
    def clear_published(path):
        """Remove this scope's receipts and vector journal after store publication."""
        for receipt in path.parent.glob(f'{path.stem}.*.receipt.json'):
            receipt.unlink()
        path.unlink(missing_ok=True)
