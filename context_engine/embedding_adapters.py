# -*- coding: utf-8 -*-
"""Credential-safe provider adapters for the provider-neutral embedding core.

The adapters accept injected transports, which keeps their contract testable
offline. Only the selected vector fields and usage can cross the response
boundary. Provider messages, URLs, headers and credentials stay in the adapter.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import hashlib
import math
import re
from urllib.parse import urlsplit, urlunsplit

from context_engine.embedding_diagnostics import capture_exception_diagnostics, exception_http_status

from context_engine.embedding_backend import (
    EmbeddingBackendError,
    EmbeddingBatchRequest,
    EmbeddingBatchResult,
    EmbeddingContractError,
    EmbeddingErrorCategory,
    EmbeddingIdentity,
    EmbeddingTaskType,
    EmbeddingUsage,
    canonical_json,
    validate_embedding_result,
    validate_safe_metadata,
)


_PROVIDER_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
_OPENAI_COMPATIBLE_OFFICIAL_ENDPOINTS = {
    "openai": "https://api.openai.com/v1",
}
_RETRYABLE_CATEGORIES = frozenset(
    {
        EmbeddingErrorCategory.RATE_LIMIT,
        EmbeddingErrorCategory.TIMEOUT,
        EmbeddingErrorCategory.UNAVAILABLE,
    }
)


def _required_provider_id(value: object) -> str:
    provider = str(value or "").strip().lower()
    if not provider or not _PROVIDER_ID_PATTERN.fullmatch(provider):
        raise EmbeddingContractError("provider must be a stable non-secret identifier")
    return provider


def _canonical_endpoint(value: str | None, *, default_endpoint: str) -> str:
    endpoint = str(value or "").strip()
    if not endpoint:
        return _required_provider_id(default_endpoint)
    parsed = urlsplit(endpoint)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise EmbeddingContractError("embedding endpoint must be an absolute http(s) URL")
    if parsed.username is not None or parsed.password is not None:
        raise EmbeddingContractError("embedding endpoint must not contain credentials")
    if parsed.query or parsed.fragment:
        raise EmbeddingContractError("embedding endpoint must not contain query or fragment data")
    scheme = parsed.scheme.lower()
    hostname = parsed.hostname.lower()
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    port = parsed.port
    if port is not None and not (
        (scheme == "https" and port == 443) or (scheme == "http" and port == 80)
    ):
        hostname = f"{hostname}:{port}"
    path = parsed.path.rstrip("/") or "/"
    return urlunsplit((scheme, hostname, path, "", ""))


def _reject_secret_url_values(value: object) -> None:
    if isinstance(value, Mapping):
        for item in value.values():
            _reject_secret_url_values(item)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _reject_secret_url_values(item)
        return
    if not isinstance(value, str) or "://" not in value:
        return
    parsed = urlsplit(value)
    if parsed.scheme.lower() not in {"http", "https"}:
        return
    if (
        parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise EmbeddingContractError(
            "provider identity configuration must not contain secret-bearing URLs"
        )


def build_provider_identity(
    *,
    backend: str,
    provider: str,
    endpoint: str | None = None,
    default_endpoint: str,
    configuration: Mapping[str, object] | None = None,
) -> str:
    """Return a stable opaque identity for one endpoint/configuration.

    Endpoint URLs are validated and hashed, never persisted verbatim. Optional
    configuration is recursively checked for credential-shaped keys before it
    participates in the hash. API keys and request headers are intentionally
    not accepted by this function.
    """

    backend_id = _required_provider_id(backend)
    provider_id = _required_provider_id(provider)
    safe_configuration = validate_safe_metadata(
        configuration or {},
        field_name="provider_identity.configuration",
    )
    _reject_secret_url_values(safe_configuration)
    payload = {
        "schema_version": 1,
        "backend": backend_id,
        "provider": provider_id,
        "endpoint": _canonical_endpoint(endpoint, default_endpoint=default_endpoint),
        "configuration": safe_configuration,
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return f"{provider_id}@sha256:{digest}"


def _resolve_openai_compatible_endpoint(
    *,
    provider: str,
    endpoint: str | None,
    transport_kind: str,
) -> tuple[str, str]:
    """Resolve and pin the endpoint used by transport and provider identity.

    LiteLLM's OpenAI default is safe only when the adapter explicitly passes
    the official base URL, preventing environment variables from changing the
    actual endpoint behind a stable identity. Other providers and preconfigured
    OpenAI clients must declare their endpoint because it cannot be inferred
    without reading transport/environment state that may contain credentials.
    """

    provider_id = _required_provider_id(provider)
    explicit = str(endpoint or "").strip()
    if explicit:
        return provider_id, _canonical_endpoint(
            explicit,
            default_endpoint=f"{provider_id}-default",
        )
    official = _OPENAI_COMPATIBLE_OFFICIAL_ENDPOINTS.get(provider_id)
    if transport_kind == "litellm" and official:
        return provider_id, official
    raise EmbeddingContractError(
        "explicit embedding endpoint is required for this provider/transport"
    )


def _field(value: object, name: str, default: object = None) -> object:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _status_code(exc: BaseException) -> int | None:
    return exception_http_status(exc)


def classify_provider_exception(exc: BaseException) -> EmbeddingErrorCategory:
    """Classify status and transport errors without provider-controlled text.

    HTTPX/httpcore use ConnectError, whose name does not contain "connection".
    Treat it as transient unavailability while preserving HTTP status precedence.
    """

    if isinstance(exc, TimeoutError):
        return EmbeddingErrorCategory.TIMEOUT
    name = type(exc).__name__.lower()
    if "cancel" in name:
        return EmbeddingErrorCategory.CANCELLED
    if "timeout" in name or "deadline" in name:
        return EmbeddingErrorCategory.TIMEOUT
    status = _status_code(exc)
    if status == 401:
        return EmbeddingErrorCategory.AUTHENTICATION
    if status == 403:
        return EmbeddingErrorCategory.PERMISSION
    if status == 429:
        return EmbeddingErrorCategory.RATE_LIMIT
    if status in {400, 404, 409, 413, 422}:
        return EmbeddingErrorCategory.INVALID_REQUEST
    if status is not None and 500 <= status <= 599:
        return EmbeddingErrorCategory.UNAVAILABLE
    if any(marker in name for marker in ("connection", "connecterror", "unavailable", "serviceerror")):
        return EmbeddingErrorCategory.UNAVAILABLE
    return EmbeddingErrorCategory.PROVIDER_ERROR


def _safe_backend_error(exc: BaseException) -> EmbeddingBackendError:
    if isinstance(exc, EmbeddingBackendError):
        return exc
    category = classify_provider_exception(exc)
    return EmbeddingBackendError(category, retryable=category in _RETRYABLE_CATEGORIES,
                                 diagnostics=capture_exception_diagnostics(exc))


def _usage_counts(response: object) -> tuple[object, object]:
    usage = _field(response, "usage") or _field(response, "usage_metadata")
    input_tokens = _field(usage, "prompt_tokens")
    if input_tokens is None:
        input_tokens = _field(usage, "input_tokens")
    if input_tokens is None:
        input_tokens = _field(usage, "prompt_token_count")
    total_tokens = _field(usage, "total_tokens")
    if total_tokens is None:
        total_tokens = _field(usage, "total_token_count")
    return input_tokens, total_tokens


def _usage(response: object) -> EmbeddingUsage:
    input_tokens, total_tokens = _usage_counts(response)
    return EmbeddingUsage(input_tokens=input_tokens, total_tokens=total_tokens)


def _gemini_usage(response: object, embeddings: Sequence[object]) -> EmbeddingUsage:
    usage = _usage(response)
    if usage.input_tokens is not None or usage.total_tokens is not None:
        return usage
    raw_token_counts = [_field(_field(item, "statistics"), "token_count") for item in embeddings]
    token_counts: list[int] = []
    for count in raw_token_counts:
        if isinstance(count, bool) or not isinstance(count, (int, float)):
            token_counts = []
            break
        numeric = float(count)
        if not math.isfinite(numeric) or numeric < 0 or not numeric.is_integer():
            token_counts = []
            break
        token_counts.append(int(numeric))
    input_tokens = None
    if token_counts and len(token_counts) == len(raw_token_counts):
        input_tokens = sum(token_counts)
    metadata: dict[str, object] = {}
    billable_characters = _field(_field(response, "metadata"), "billable_character_count")
    if isinstance(billable_characters, int) and not isinstance(billable_characters, bool):
        metadata["billable_character_count"] = billable_characters
    truncated_count = sum(
        1 for item in embeddings if _field(_field(item, "statistics"), "truncated") is True
    )
    if truncated_count:
        metadata["truncated_input_count"] = truncated_count
    return EmbeddingUsage(
        input_tokens=input_tokens,
        total_tokens=input_tokens,
        metadata=metadata,
    )


def _capture_vector(value: object) -> list[int | float | None] | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return None
    # Null preserves a validation failure without retaining provider text,
    # nested objects or JSON-incompatible non-finite numbers.
    return [
        int(item) if isinstance(item, int) and not isinstance(item, bool)
        else float(item) if isinstance(item, float) and math.isfinite(item)
        else None
        for item in value
    ]


def _capture_response(response: object, *, gemini: bool) -> dict[str, object]:
    """Collect allowlisted response fields without validating vectors or indices."""
    items = _field(response, "embeddings" if gemini else "data", ())
    if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
        rows = []
        vector_field = "values" if gemini else "embedding"
        for offset, item in enumerate(items):
            index = offset if gemini else _field(item, "index", offset)
            rows.append({
                "index": int(index) if isinstance(index, int) and not isinstance(index, bool) else None,
                "vector": _capture_vector(_field(item, vector_field)),
            })
    else:
        rows = None
    invalid_usage = False
    try:
        usage = _gemini_usage(response, items if rows is not None else ()) if gemini else _usage(response)
    except (EmbeddingContractError, OverflowError):
        invalid_usage = True
        input_tokens, total_tokens = _usage_counts(response)
        usage = EmbeddingUsage(
            input_tokens=input_tokens if type(input_tokens) is int and input_tokens >= 0 else None,
            total_tokens=total_tokens if type(total_tokens) is int and total_tokens >= 0 else None,
        )
    return {
        "response_payload": {"schema_version": 1, "rows": rows, "invalid_usage": invalid_usage},
        "usage_metadata": usage.to_dict(),
    }


def decode_embedding_receipt(
    request: EmbeddingBatchRequest, receipt: Mapping[str, object],
) -> EmbeddingBatchResult:
    """Validate captured response fields without a client or another provider call."""
    try:
        payload = receipt["response_payload"]
        rows = payload["rows"]
        if not isinstance(rows, list):
            raise EmbeddingContractError("provider embeddings must be a sequence")
        indices = [row["index"] for row in rows]
        if (any(type(index) is not int for index in indices)
                or sorted(indices) != list(range(len(rows)))):
            raise EmbeddingContractError("provider embedding indices are invalid")
        if payload["invalid_usage"]:
            raise EmbeddingContractError("provider embedding usage is invalid")
        vectors = tuple(row["vector"] for row in sorted(rows, key=lambda row: row["index"]))
        result = EmbeddingBatchResult(
            identity=request.identity,
            request_fingerprint=request.fingerprint,
            vectors=vectors,
            usage=EmbeddingUsage(**receipt["usage_metadata"]),
            metadata={"adapter": request.identity.backend},
        )
        return validate_embedding_result(request, result)
    except (EmbeddingContractError, KeyError, TypeError, OverflowError) as exc:
        raise EmbeddingBackendError(
            EmbeddingErrorCategory.INVALID_RESPONSE, diagnostics=capture_exception_diagnostics(exc),
        ) from None


class GeminiEmbeddingAdapter:
    """Google GenAI embedding adapter with explicit retrieval task mapping."""

    backend = "google_genai"

    def __init__(
        self,
        *,
        client: object,
        model: str,
        output_dimension: int,
        provider: str = "google_ai",
        endpoint: str | None = None,
        identity_configuration: Mapping[str, object] | None = None,
        config_factory: Callable[..., object] | None = None,
    ) -> None:
        self._client = client
        self._model = str(model or "").strip()
        self._output_dimension = output_dimension
        self._provider_identity = build_provider_identity(
            backend=self.backend,
            provider=provider,
            endpoint=endpoint,
            default_endpoint="google-ai-api",
            configuration=identity_configuration,
        )
        self._config_factory = config_factory or self._default_config_factory
        # Validate model/dimension at construction without inventing a task.
        self.identity(EmbeddingTaskType.DOCUMENT)

    @staticmethod
    def _default_config_factory(**kwargs: object) -> object:
        from google.genai import types

        timeout_ms = max(1, round(float(kwargs.pop("timeout_seconds")) * 1000))
        return types.EmbedContentConfig(
            **kwargs,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

    def identity(self, task_type: EmbeddingTaskType) -> EmbeddingIdentity:
        return EmbeddingIdentity(
            backend=self.backend,
            provider=self._provider_identity,
            model=self._model,
            task_type=task_type,
            output_dimension=self._output_dimension,
        )

    def embed(self, request: EmbeddingBatchRequest) -> EmbeddingBatchResult:
        return decode_embedding_receipt(request, self.receive(request))

    def receive(self, request: EmbeddingBatchRequest) -> dict[str, object]:
        """Return safe provider response fields before vector validation."""
        expected = self.identity(request.identity.task_type)
        if request.identity != expected:
            raise EmbeddingBackendError(EmbeddingErrorCategory.INVALID_REQUEST)
        native_task = {
            EmbeddingTaskType.DOCUMENT: "RETRIEVAL_DOCUMENT",
            EmbeddingTaskType.QUERY: "RETRIEVAL_QUERY",
        }[request.identity.task_type]
        try:
            config = self._config_factory(
                task_type=native_task,
                output_dimensionality=request.identity.output_dimension,
                timeout_seconds=request.timeout_seconds,
            )
            response = self._client.models.embed_content(
                model=request.identity.model,
                contents=list(request.inputs),
                config=config,
            )
            return _capture_response(response, gemini=True)
        except EmbeddingBackendError:
            raise
        except EmbeddingContractError as exc:
            raise EmbeddingBackendError(EmbeddingErrorCategory.INVALID_RESPONSE,
                diagnostics=capture_exception_diagnostics(exc)) from None
        except Exception as exc:
            raise _safe_backend_error(exc) from None


class OpenAICompatibleEmbeddingAdapter:
    """Adapter for LiteLLM or an OpenAI-compatible ``embeddings.create`` callable.

    Requests float encoding explicitly because the core consumes numeric vectors.
    A LiteLLM local validation error naming this optional parameter allows
    one call without it; other failures and vector validation remain unchanged.
    """

    backend = "openai_compatible"

    def __init__(
        self,
        *,
        transport: Callable[..., object],
        model: str,
        output_dimension: int,
        provider: str,
        endpoint: str | None = None,
        identity_configuration: Mapping[str, object] | None = None,
        transport_kind: str = "litellm",
        api_key: str | None = None,
        request_headers: Mapping[str, str] | None = None,
    ) -> None:
        if not callable(transport):
            raise EmbeddingContractError("transport must be callable")
        if transport_kind not in {"litellm", "openai_client"}:
            raise EmbeddingContractError("transport_kind must be litellm or openai_client")
        provider_id, resolved_endpoint = _resolve_openai_compatible_endpoint(
            provider=provider,
            endpoint=endpoint,
            transport_kind=transport_kind,
        )
        if transport_kind == "openai_client" and (api_key is not None or bool(request_headers)):
            raise EmbeddingContractError(
                "api_key and request_headers must be configured on the OpenAI client transport"
            )
        self._transport = transport
        self._transport_kind = transport_kind
        self._model = str(model or "").strip()
        self._output_dimension = output_dimension
        self._endpoint = resolved_endpoint
        self._api_key = api_key
        self._request_headers = dict(request_headers or {})
        self._provider_identity = build_provider_identity(
            backend=self.backend,
            provider=provider_id,
            endpoint=resolved_endpoint,
            default_endpoint=f"{provider_id}-default",
            configuration=identity_configuration,
        )
        self.identity(EmbeddingTaskType.DOCUMENT)

    def identity(self, task_type: EmbeddingTaskType) -> EmbeddingIdentity:
        return EmbeddingIdentity(
            backend=self.backend,
            provider=self._provider_identity,
            model=self._model,
            task_type=task_type,
            output_dimension=self._output_dimension,
        )

    def _transport_kwargs(self, request: EmbeddingBatchRequest) -> dict[str, object]:
        kwargs: dict[str, object] = {
            "model": request.identity.model,
            "input": list(request.inputs),
            "dimensions": request.identity.output_dimension,
            "encoding_format": "float",
            "timeout": request.timeout_seconds,
        }
        if self._transport_kind == "litellm":
            if self._endpoint:
                kwargs["api_base"] = self._endpoint
            if self._api_key is not None:
                kwargs["api_key"] = self._api_key
            if self._request_headers:
                kwargs["extra_headers"] = dict(self._request_headers)
        return kwargs

    def _call_transport(self, request: EmbeddingBatchRequest) -> object:
        """Omit encoding only after LiteLLM's typed local parameter rejection.

        Do not retry HTTP failures or drop dimensions/identity fields. Import the
        optional SDK only when its validation exception is actually encountered;
        its message is inspected locally and never included in public errors.
        """
        kwargs = self._transport_kwargs(request)
        try:
            return self._transport(**kwargs)
        except Exception as exc:
            if self._transport_kind != "litellm" or not any(
                cls.__name__ == "UnsupportedParamsError" for cls in type(exc).__mro__
            ):
                raise
            try:
                from litellm import UnsupportedParamsError
            except ImportError:
                raise exc from None
            if not isinstance(exc, UnsupportedParamsError) or not re.search(
                r"['\"]encoding_format['\"]\s*:", str(getattr(exc, "message", exc))
            ):
                raise
        kwargs.pop("encoding_format")
        return self._transport(**kwargs)

    def embed(self, request: EmbeddingBatchRequest) -> EmbeddingBatchResult:
        return decode_embedding_receipt(request, self.receive(request))

    def receive(self, request: EmbeddingBatchRequest) -> dict[str, object]:
        """Return safe provider response fields before vector validation."""
        expected = self.identity(request.identity.task_type)
        if request.identity != expected:
            raise EmbeddingBackendError(EmbeddingErrorCategory.INVALID_REQUEST)
        try:
            response = self._call_transport(request)
            return _capture_response(response, gemini=False)
        except EmbeddingBackendError:
            raise
        except EmbeddingContractError as exc:
            raise EmbeddingBackendError(EmbeddingErrorCategory.INVALID_RESPONSE,
                diagnostics=capture_exception_diagnostics(exc)) from None
        except Exception as exc:
            raise _safe_backend_error(exc) from None
