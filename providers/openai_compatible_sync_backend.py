"""Direct OpenAI Chat Completions-compatible sync backend (issue #431 S1).

This backend speaks the OpenAI Chat Completions wire format over the standard
library HTTP client.  It deliberately does not import LiteLLM, and it never
stores provider response text in errors: callers receive the shared
``SyncBackendError`` category contract instead.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import socket
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from providers.openai_compatible_connection import (
    OpenAICompatibleConnection,
    redacted_endpoint,
)
from providers.openai_compatible_contract import (
    DEFAULT_STRUCTURED_OUTPUT_MODE,
    REQUEST_BODY_PARAM_KEYS,
    STRUCTURED_OUTPUT_MODES,
    inspect_reasoning_effort_response,
    validate_reasoning_effort,
)
from providers.sync_model_backend import (
    SYNC_EXECUTION_MODE,
    SyncBackendError,
    SyncGenerationRequest,
    SyncGenerationResult,
    normalize_sync_timeout_seconds,
)

# Gemini-only / adapter-internal options that must never leak into a Chat
# Completions body.  ``safety_settings`` fails closed because dropping it would
# silently change user intent; ``thinking_config`` has no provider-neutral
# meaning and is reported as an ignored option.
_GEMINI_ONLY_KEYS = frozenset({
    "response_mime_type",
    "response_schema_name",
    "http_options",
})
_IGNORED_OPTION_KEYS = frozenset({
    "thinking_config",
})
_UNSUPPORTED_OPTION_KEYS = frozenset({
    "safety_settings",
})

_STRUCTURED_OUTPUT_MARKERS = (
    "response_format",
    "json_schema",
    "json schema",
    "structured output",
    "response schema",
)
_REASONING_EFFORT_MARKERS = (
    "reasoning_effort",
    "reasoning.effort",
    "reasoning effort",
)


@dataclass(frozen=True)
class HTTPResponse:
    """Transport-neutral response used by the default and injected transports."""

    status: int
    headers: Mapping[str, str]
    body: bytes


Transport = Callable[[urllib.request.Request, float], HTTPResponse]


def _header_value(headers: Mapping[str, str], name: str) -> str:
    """Return a header value matched case-insensitively."""

    target = name.casefold()
    for key, value in headers.items():
        if str(key).casefold() == target:
            return str(value or "")
    return ""


def _default_transport(
    request: urllib.request.Request,
    timeout: float,
) -> HTTPResponse:
    """Send one HTTP request with ``urllib`` and normalize non-2xx responses."""

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_type = str(response.headers.get("Content-Type") or "").casefold()
            if "text/event-stream" in content_type:
                chunks: list[bytes] = []
                while True:
                    line = response.readline()
                    if not line:
                        break
                    chunks.append(line)
                    if line.strip() == b"data: [DONE]":
                        break
                body = b"".join(chunks)
            else:
                body = response.read()
            return HTTPResponse(
                status=int(getattr(response, "status", 200) or 200),
                headers=dict(response.headers.items()),
                body=body,
            )
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read()
        except Exception:
            body = b""
        return HTTPResponse(
            status=int(getattr(exc, "code", 0) or 0),
            headers=dict(exc.headers.items()) if exc.headers else {},
            body=body,
        )


def _instruction_text(value: Any) -> str:
    """Flatten the shared instruction shape (string or Gemini parts) to text."""

    if not isinstance(value, Mapping):
        return str(value or "")
    parts = value.get("parts") or []
    return "\n".join(
        str(part.get("text") or "")
        for part in parts
        if isinstance(part, Mapping)
    )


def _build_messages(contents: Any, config: Mapping[str, Any]) -> list[dict[str, str]]:
    """Map the provider-neutral sync request into Chat Completions messages."""

    messages: list[dict[str, str]] = []
    if config.get("system_instruction"):
        messages.append({
            "role": "system",
            "content": _instruction_text(config["system_instruction"]),
        })
    if isinstance(contents, str):
        messages.append({"role": "user", "content": contents})
        return messages
    if not isinstance(contents, list):
        raise SyncBackendError(
            "unsupported_capability",
            request_metadata={"reason": "contents_not_text"},
        )
    for entry in contents:
        if not isinstance(entry, Mapping):
            raise SyncBackendError(
                "unsupported_capability",
                request_metadata={"reason": "message_not_object"},
            )
        messages.append({
            "role": str(entry.get("role") or "user"),
            "content": (
                str(entry.get("content") or "")
                if "content" in entry
                else _instruction_text(entry)
            ),
        })
    return messages


def _schema_name(schema: Mapping[str, Any]) -> str:
    """Derive a stable schema name from the shared response envelope."""

    properties = schema.get("properties") if isinstance(schema, Mapping) else {}
    envelope_key = next(
        (
            key
            for key in ("translations", "revisions", "candidates")
            if isinstance(properties, Mapping) and key in properties
        ),
        "model",
    )
    return f"{envelope_key}_response"


def _text_from_content(content: Any) -> str:
    """Extract final text from a Chat Completions message content value."""

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if not isinstance(item, Mapping):
                continue
            text = item.get("text")
            if isinstance(text, str):
                parts.append(text)
        return "".join(parts)
    return ""


def _reasoning_text(message: Mapping[str, Any], choice: Mapping[str, Any]) -> str:
    """Return provider reasoning text without mixing it into final output."""

    for source in (message, choice):
        for key in ("reasoning_content", "reasoning"):
            value = source.get(key)
            if isinstance(value, str) and value:
                return value
    return ""


def _classify_http_error(
    status: int,
    body_text: str,
    *,
    structured_output_requested: bool,
    reasoning_effort_requested: bool = False,
) -> tuple[str, str]:
    """Map an HTTP failure to a shared category and stable reason code."""

    if status in {401, 403}:
        return "authentication", "http_authentication"
    if status == 429:
        return "rate_limit", "http_rate_limit"
    if status == 408:
        return "timeout", "http_timeout"
    if status in {500, 502, 503, 504}:
        return "service_unavailable", "http_service_unavailable"
    lowered = str(body_text or "").casefold()
    if reasoning_effort_requested and status in {400, 422} and (
        any(marker in lowered for marker in _REASONING_EFFORT_MARKERS)
        or ("unsupported_value" in lowered and "effort" in lowered)
    ):
        return "unsupported_capability", "reasoning_effort_unsupported"
    if structured_output_requested and any(
        marker in lowered for marker in _STRUCTURED_OUTPUT_MARKERS
    ):
        return "unsupported_capability", "structured_output_unsupported"
    if status in {400, 404, 422} and any(
        marker in lowered
        for marker in ("unsupported", "not support", "unknown parameter")
    ):
        return "unsupported_capability", "provider_capability_unsupported"
    return "provider_error", "http_provider_error"


def _classify_transport_error(exc: BaseException) -> tuple[str, str]:
    """Map transport-level exceptions to a shared category and reason code."""

    if isinstance(exc, (socket.timeout, TimeoutError)):
        return "timeout", "transport_timeout"
    if isinstance(exc, urllib.error.URLError):
        reason = getattr(exc, "reason", None)
        if isinstance(reason, (socket.timeout, TimeoutError)):
            return "timeout", "transport_timeout"
        if isinstance(reason, ssl.SSLCertVerificationError):
            return "provider_error", "transport_error"
        return "service_unavailable", "transport_error"
    if isinstance(exc, ssl.SSLCertVerificationError):
        return "provider_error", "transport_error"
    return "service_unavailable", "transport_error"


def _classify_stream_error(error_obj: Any) -> str:
    """Map an SSE mid-stream error object to a shared category."""

    if isinstance(error_obj, Mapping):
        raw_status = error_obj.get("status_code", error_obj.get("code"))
        try:
            status = int(raw_status)
        except (TypeError, ValueError, OverflowError):
            status = None
        if status in {401, 403}:
            return "authentication"
        if status == 429:
            return "rate_limit"
        if status == 408:
            return "timeout"
        if status in {500, 502, 503, 504}:
            return "service_unavailable"
    return "provider_error"


def _assemble_sse_payload(
    body_text: str,
    *,
    request_metadata: Mapping[str, Any] | None,
    status_code: int,
) -> dict[str, Any]:
    """Fold OpenAI-compatible SSE ``data:`` chunks into one Chat Completion."""

    saw_chunk = False
    saw_done = False
    response_id = ""
    finish_reason = ""
    echoed_effort: str | None = None
    echoed_reasoning_meta: Mapping[str, Any] | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: Mapping[str, Any] | None = None
    base_meta = dict(request_metadata or {})

    for line in body_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(":") or not stripped.startswith("data:"):
            continue
        data = stripped[5:].strip()
        if not data:
            continue
        if data == "[DONE]":
            saw_done = True
            break
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError as exc:
            raise SyncBackendError(
                "invalid_response",
                request_metadata={
                    **base_meta,
                    "status_code": status_code,
                    "reason": "response_not_json",
                },
            ) from exc
        if not isinstance(chunk, Mapping):
            raise SyncBackendError(
                "invalid_response",
                request_metadata={
                    **base_meta,
                    "status_code": status_code,
                    "reason": "response_not_json",
                },
            )
        if chunk.get("error"):
            raise SyncBackendError(
                _classify_stream_error(chunk["error"]),
                request_metadata={
                    **base_meta,
                    "status_code": status_code,
                    "reason": "stream_error",
                },
            )
        saw_chunk = True
        if not response_id:
            response_id = str(chunk.get("id") or "").strip()
        if echoed_effort is None and isinstance(chunk.get("reasoning_effort"), str):
            echoed_effort = chunk["reasoning_effort"]
        if echoed_reasoning_meta is None and isinstance(chunk.get("reasoning"), Mapping):
            echoed_reasoning_meta = chunk["reasoning"]
        chunk_usage = chunk.get("usage")
        if isinstance(chunk_usage, Mapping) and chunk_usage:
            usage = chunk_usage
        elif isinstance(chunk.get("usage_metadata"), Mapping) and chunk.get("usage_metadata"):
            usage = chunk["usage_metadata"]
        choices = chunk.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            choice = choices[0]
            delta = (
                choice.get("delta")
                if isinstance(choice.get("delta"), Mapping)
                else (
                    choice.get("message")
                    if isinstance(choice.get("message"), Mapping)
                    else {}
                )
            )
            content_piece = _text_from_content(delta.get("content"))
            if content_piece:
                content_parts.append(content_piece)
            reasoning_piece = _reasoning_text(delta, choice)
            if reasoning_piece:
                reasoning_parts.append(reasoning_piece)
            if choice.get("finish_reason"):
                finish_reason = str(choice["finish_reason"])

    if not saw_chunk:
        raise SyncBackendError(
            "invalid_response",
            request_metadata={
                **base_meta,
                "status_code": status_code,
                "reason": "empty_response_text",
            },
        )
    if not saw_done and not finish_reason:
        raise SyncBackendError(
            "service_unavailable",
            request_metadata={
                **base_meta,
                "status_code": status_code,
                "reason": "incomplete_stream",
            },
        )

    message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts),
    }
    reasoning_text = "".join(reasoning_parts)
    if reasoning_text:
        message["reasoning_content"] = reasoning_text
    assembled: dict[str, Any] = {
        "id": response_id,
        "object": "chat.completion",
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }],
    }
    if usage:
        assembled["usage"] = dict(usage)
    if echoed_effort is not None:
        assembled["reasoning_effort"] = echoed_effort
    elif echoed_reasoning_meta is not None:
        assembled["reasoning"] = dict(echoed_reasoning_meta)
    return assembled


class OpenAICompatibleSyncBackend:
    """Chat Completions transport for the direct ``openai_compatible`` adapter."""

    def __init__(
        self,
        *,
        provider: str,
        base_url: str,
        credential_ref: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
        capability_overrides: Mapping[str, Any] | None = None,
        structured_output_mode: str = DEFAULT_STRUCTURED_OUTPUT_MODE,
        api_key: str | None = None,
        transport: Transport | None = None,
    ) -> None:
        self.provider = str(provider or "openai_compatible")
        self._connection = OpenAICompatibleConnection(
            provider=self.provider,
            base_url=str(base_url or ""),
            credential_ref=credential_ref,
            extra_headers=extra_headers,
            api_key=api_key,
        )
        self._params = dict(params or {})
        self._capability_overrides = dict(capability_overrides or {})
        self._structured_output_mode = str(
            structured_output_mode or DEFAULT_STRUCTURED_OUTPUT_MODE
        ).strip()
        self._transport = transport or _default_transport

    # ------------------------------------------------------------------
    # Public backend contract
    # ------------------------------------------------------------------
    def generate(self, request: SyncGenerationRequest) -> SyncGenerationResult:
        payload, request_metadata = self._build_payload(request)
        stream = bool(payload.get("stream"))
        headers = self._build_headers(stream=stream)
        timeout = normalize_sync_timeout_seconds(
            self._effective_config(request).get("timeout")
        )
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            http_request = urllib.request.Request(
                self._chat_completions_url(),
                data=body,
                headers=headers,
                method="POST",
            )
        except (UnicodeEncodeError, ValueError) as exc:
            raise SyncBackendError(
                "unsupported_capability",
                request_metadata={
                    **request_metadata,
                    "reason": "invalid_request",
                },
            ) from exc
        try:
            response = self._transport(http_request, timeout)
        except (
            socket.timeout,
            TimeoutError,
            urllib.error.URLError,
            http.client.HTTPException,
            OSError,
        ) as exc:
            category, reason = _classify_transport_error(exc)
            raise SyncBackendError(
                category,
                request_metadata={
                    **request_metadata,
                    "reason": reason,
                },
            ) from exc

        body_text = response.body.decode("utf-8", errors="replace")
        if response.status < 200 or response.status >= 300:
            category, reason = _classify_http_error(
                response.status,
                body_text,
                structured_output_requested=(
                    "response_format" in payload
                ),
                reasoning_effort_requested=(
                    "reasoning_effort" in payload
                ),
            )
            retry_after_seconds = None
            if response.status in {429, 503}:
                from execution.sync_concurrency import parse_retry_after_seconds

                retry_after_seconds = parse_retry_after_seconds(
                    _header_value(response.headers, "Retry-After")
                )
            metadata = {
                **request_metadata,
                "status_code": response.status,
                "reason": reason,
            }
            if retry_after_seconds is not None:
                metadata["retry_after_seconds"] = retry_after_seconds
            raise SyncBackendError(
                category,
                request_metadata=metadata,
                retry_after_seconds=retry_after_seconds,
            )
        return self._build_result(
            request,
            body_text,
            request_metadata=request_metadata,
            status_code=response.status,
            content_type=_header_value(response.headers, "Content-Type"),
            stream=stream,
        )

    async def generate_async(
        self,
        request: SyncGenerationRequest,
    ) -> SyncGenerationResult:
        """Run the blocking transport off the event loop for GUI/probe callers."""

        return await asyncio.to_thread(self.generate, request)

    # ------------------------------------------------------------------
    # Request construction
    # ------------------------------------------------------------------
    def _effective_config(self, request: SyncGenerationRequest) -> dict[str, Any]:
        """Merge request defaults with model-level profile params.

        The plan / caller config supplies task defaults; ModelProfile params are
        the model-level explicit override and therefore win on collision.
        An explicit ``response_mime_type=text/plain`` is a task output contract,
        so plain-text analysis does not inherit the profile's JSON response mode.
        """

        config = dict(request.config or {})
        config.update(self._params)
        return config

    def _chat_completions_url(self) -> str:
        return self._connection.chat_completions_url()

    def _redacted_request_url(self) -> str:
        """Return the request URL without query/fragment for diagnostics."""

        return redacted_endpoint(self._chat_completions_url())

    def _build_headers(self, *, stream: bool = False) -> dict[str, str]:
        headers = self._connection.request_headers()
        if stream and not any(
            str(key).casefold() == "accept"
            for key in self._connection.extra_headers
        ):
            headers["Accept"] = "text/event-stream"
        return headers

    def _build_payload(
        self,
        request: SyncGenerationRequest,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        config = self._effective_config(request)
        unsupported = sorted(
            option
            for option in _UNSUPPORTED_OPTION_KEYS
            if config.get(option)
        )
        if unsupported:
            raise SyncBackendError(
                "unsupported_capability",
                request_metadata={
                    "provider": self.provider,
                    "reason": "gemini_only_option",
                    "option": unsupported[0],
                },
            )
        ignored = sorted(
            (_IGNORED_OPTION_KEYS | _GEMINI_ONLY_KEYS) & set(config)
        )
        raw_stream = config.get("stream", False)
        if raw_stream is None:
            stream = False
        elif isinstance(raw_stream, bool):
            stream = raw_stream
        else:
            raise SyncBackendError(
                "unsupported_capability",
                request_metadata={
                    "provider": self.provider,
                    "reason": "invalid_stream_option",
                },
            )
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": _build_messages(request.contents, config),
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        for key in REQUEST_BODY_PARAM_KEYS:
            if key in config and config[key] is not None:
                payload[key] = config[key]
        reasoning_assessment = validate_reasoning_effort(
            config.get("reasoning_effort"),
            provider=self.provider,
            base_url=self._connection.base_url,
            model=request.model,
            capability_overrides=self._capability_overrides,
        )
        if not reasoning_assessment.valid:
            raise SyncBackendError(
                "unsupported_capability",
                request_metadata={
                    "provider": self.provider,
                    "reason": reasoning_assessment.issue_code,
                    "reasoning_effort_requested": reasoning_assessment.requested,
                    "reasoning_effort_source": reasoning_assessment.source,
                    "reasoning_effort_verification_status": reasoning_assessment.verification_status,
                },
            )
        if reasoning_assessment.requested is not None:
            payload["reasoning_effort"] = reasoning_assessment.requested
        max_output_tokens = config.get("max_output_tokens")
        if max_output_tokens is not None:
            try:
                parsed_limit = int(max_output_tokens)
            except (TypeError, ValueError, OverflowError):
                raise SyncBackendError(
                    "unsupported_capability",
                    request_metadata={
                        "provider": self.provider,
                        "reason": "invalid_max_output_tokens",
                    },
                )
            if parsed_limit > 0:
                payload["max_tokens"] = parsed_limit
        mode = str(
            config.get("structured_output_mode")
            or self._structured_output_mode
            or DEFAULT_STRUCTURED_OUTPUT_MODE
        ).strip()
        if mode not in STRUCTURED_OUTPUT_MODES:
            raise SyncBackendError(
                "unsupported_capability",
                request_metadata={
                    "provider": self.provider,
                    "reason": "unsupported_structured_output_mode",
                },
            )
        schema = config.get("response_json_schema")
        schema = dict(schema) if isinstance(schema, Mapping) else {}
        plain_text = config.get("response_mime_type") == "text/plain"
        if plain_text and schema:
            raise SyncBackendError(
                "unsupported_capability",
                request_metadata={"provider": self.provider, "reason": "conflicting_response_contract"},
            )
        if plain_text:
            ignored = [key for key in ignored if key != "response_mime_type"]
        elif mode == "strict_json_schema":
            if not schema:
                raise SyncBackendError(
                    "unsupported_capability",
                    request_metadata={
                        "provider": self.provider,
                        "reason": "missing_response_schema",
                    },
                )
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": _schema_name(schema),
                    "schema": schema,
                    "strict": True,
                },
            }
        elif mode == "json_object":
            payload["response_format"] = {"type": "json_object"}
        metadata: dict[str, Any] = {
            "provider": self.provider,
            "structured_output_mode": "text" if plain_text else mode,
            "request_url": self._redacted_request_url(),
            "reasoning_effort_requested": reasoning_assessment.requested,
            "reasoning_effort_source": reasoning_assessment.source,
            "reasoning_effort_capability_basis": reasoning_assessment.capability_basis,
            "reasoning_effort_verification_status": reasoning_assessment.verification_status,
        }
        if ignored:
            metadata["ignored_provider_options"] = ignored
        return payload, metadata

    # ------------------------------------------------------------------
    # Response construction
    # ------------------------------------------------------------------
    def _build_result(
        self,
        request: SyncGenerationRequest,
        body_text: str,
        *,
        request_metadata: Mapping[str, Any] | None,
        status_code: int,
        content_type: str = "",
        stream: bool = False,
    ) -> SyncGenerationResult:
        is_sse = stream and (
            "text/event-stream" in content_type.casefold()
            or body_text.lstrip().startswith(("data:", ":"))
        )
        if is_sse:
            payload: Any = _assemble_sse_payload(
                body_text,
                request_metadata=request_metadata,
                status_code=status_code,
            )
        else:
            try:
                payload = json.loads(body_text)
            except json.JSONDecodeError as exc:
                raise SyncBackendError(
                    "invalid_response",
                    request_metadata={
                        **dict(request_metadata or {}),
                        "status_code": status_code,
                        "reason": "response_not_json",
                    },
                ) from exc
        if not isinstance(payload, Mapping):
            raise SyncBackendError(
                "invalid_response",
                request_metadata={
                    **dict(request_metadata or {}),
                    "status_code": status_code,
                    "reason": "response_not_object",
                },
            )
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise SyncBackendError(
                "invalid_response",
                request_metadata={
                    **dict(request_metadata or {}),
                    "status_code": status_code,
                    "reason": "choices_missing",
                },
            )
        choice = choices[0] if isinstance(choices[0], Mapping) else {}
        message = choice.get("message")
        message = message if isinstance(message, Mapping) else {}
        response_text = _text_from_content(message.get("content"))
        if not response_text.strip():
            raise SyncBackendError(
                "invalid_response",
                request_metadata={
                    **dict(request_metadata or {}),
                    "status_code": status_code,
                    "reason": "empty_response_text",
                },
            )
        parsed: Any = None
        stripped = response_text.strip()
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                parsed = None
        usage = payload.get("usage")
        if not isinstance(usage, Mapping):
            usage = payload.get("usage_metadata")
        reasoning = _reasoning_text(message, choice)
        effort_info = inspect_reasoning_effort_response(
            payload,
            requested=(request_metadata or {}).get("reasoning_effort_requested"),
        )
        response_id = str(payload.get("id") or "").strip()
        return SyncGenerationResult(
            provider=self.provider,
            model=request.model,
            execution_mode=SYNC_EXECUTION_MODE,
            response_payload=dict(payload),
            response_text=response_text,
            parsed=parsed,
            finish_reason=str(choice.get("finish_reason") or ""),
            usage_metadata=dict(usage) if isinstance(usage, Mapping) else {},
            output_diagnostics={
                "reasoning_present": bool(reasoning),
                "reasoning_chars": len(reasoning),
                **effort_info,
            },
            request_metadata={
                **dict(request_metadata or {}),
                **effort_info,
                "status_code": status_code,
                "response_id": response_id,
            },
        )
