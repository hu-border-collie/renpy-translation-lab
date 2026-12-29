"""Offline contract tests for the direct OpenAI-compatible sync backend (#431 S1)."""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import socket
import ssl
import threading
import unittest
import urllib.error
from unittest import mock

from providers.openai_compatible_sync_backend import (
    HTTPResponse,
    OpenAICompatibleSyncBackend,
    _default_transport,
)
from providers.sync_model_backend import SyncBackendError, SyncGenerationRequest


def json_response(
    payload: dict,
    *,
    status: int = 200,
    headers: dict | None = None,
) -> HTTPResponse:
    return HTTPResponse(
        status=status,
        headers=dict(headers or {"Content-Type": "application/json"}),
        body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
    )


def chat_payload(
    *,
    content: str = '{"translations": []}',
    reasoning: str = "",
    finish_reason: str = "stop",
    usage: dict | None = None,
) -> dict:
    message: dict = {"content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    return {
        "id": "chatcmpl-test",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": dict(
            usage
            or {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
        ),
    }


class RecordingTransport:
    """Capture one request and return a queued response/exception."""

    def __init__(self, response=None, *, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict] = []

    def __call__(self, request, timeout):
        self.calls.append(
            {
                "url": request.full_url,
                "headers": dict(request.headers),
                "body": json.loads(request.data.decode("utf-8")),
                "timeout": timeout,
            }
        )
        if self.error is not None:
            raise self.error
        return self.response


def header_value(headers: dict, name: str) -> str | None:
    """Case-insensitive header lookup; urllib normalizes header casing."""

    target = name.casefold()
    for key, value in headers.items():
        if str(key).casefold() == target:
            return value
    return None


def make_backend(
    transport,
    *,
    credential_ref: dict | None = None,
    params: dict | None = None,
    structured_output_mode: str = "prompt_only_json",
    extra_headers: dict | None = None,
    api_key: str | None = None,
) -> OpenAICompatibleSyncBackend:
    return OpenAICompatibleSyncBackend(
        provider="openai",
        base_url="https://api.example/v1",
        credential_ref=credential_ref or {"kind": "none"},
        params=params,
        structured_output_mode=structured_output_mode,
        extra_headers=extra_headers,
        api_key=api_key,
        transport=transport,
    )


class RequestShapeTests(unittest.TestCase):
    def test_keyword_json_object_prompt_exposes_numeric_confidence_contract(self) -> None:
        from quality_review import translation_core as core

        units = [{"id": "kw-1", "text": "Cross Moonstone Bridge."}]
        candidate = {
            "source": "Moonstone Bridge", "suggested_target": "月石桥",
            "category": "place", "confidence": 0.9, "evidence": "kw-1",
            "source_item_ids": ["kw-1"],
        }
        payload = {"candidates": [candidate], "chunk_summary": "", "summary_evidence_item_ids": []}
        transport = RecordingTransport(json_response(chat_payload(content=json.dumps(payload))))
        backend = make_backend(transport, structured_output_mode="json_object")
        result = backend.generate(SyncGenerationRequest(
            model="model-x", contents=core.build_keyword_user_prompt(units),
            config={"response_json_schema": core.build_keyword_schema()},
        ))
        body = transport.calls[0]["body"]
        self.assertEqual(body["response_format"], {"type": "json_object"})
        prompt = body["messages"][0]["content"]
        self.assertRegex(prompt, r"confidence.*JSON number.*0.*1")
        valid = core.validate_model_response(
            json.loads(result.response_text), mode=core.MODE_KEYWORD_EXTRACTION, expected_units=units,
        )
        self.assertTrue(valid.complete)
        candidate["confidence"] = "high"
        invalid = core.validate_model_response(
            payload, mode=core.MODE_KEYWORD_EXTRACTION, expected_units=units,
        )
        self.assertFalse(invalid.complete)
        self.assertIn("result_invalid_field_type", invalid.reason_counts())

    def test_plain_text_analysis_does_not_inherit_json_profile_format(self) -> None:
        from quality_review.project_analysis_llm import complete_analysis_text
        for mode in ("json_object", "strict_json_schema"):
            with self.subTest(mode=mode):
                transport = RecordingTransport(json_response(chat_payload(content="A traveler crosses the bridge.")))
                backend = make_backend(transport, structured_output_mode=mode)
                text, _usage = complete_analysis_text(
                    backend.generate, model="model-x", system="Summarize the scene.",
                    user="A traveler crosses the bridge.",
                )
                self.assertEqual(text, "A traveler crosses the bridge.")
                self.assertNotIn("response_format", transport.calls[0]["body"])

    def test_plain_text_and_json_schema_conflict_fails_before_dispatch(self) -> None:
        transport = RecordingTransport(json_response(chat_payload()))
        backend = make_backend(transport, structured_output_mode="json_object")
        with self.assertRaises(SyncBackendError) as captured:
            backend.generate(SyncGenerationRequest(
                model="model-x", contents="hello", config={
                    "response_mime_type": "text/plain",
                    "response_json_schema": {"type": "object"},
                },
            ))
        self.assertEqual(captured.exception.category, "unsupported_capability")
        self.assertEqual(transport.calls, [])

    def test_chat_completions_request_shape(self) -> None:
        transport = RecordingTransport(json_response(chat_payload()))
        backend = make_backend(transport, params={"temperature": 0.2, "max_output_tokens": 256})
        result = backend.generate(
            SyncGenerationRequest(
                model="org/model-x",
                contents="hello",
                config={
                    "system_instruction": "system prompt",
                    "timeout": 30,
                },
            )
        )

        call = transport.calls[0]
        self.assertEqual(call["url"], "https://api.example/v1/chat/completions")
        self.assertEqual(call["timeout"], 30)
        self.assertEqual(
            call["body"]["messages"],
            [
                {"role": "system", "content": "system prompt"},
                {"role": "user", "content": "hello"},
            ],
        )
        self.assertEqual(call["body"]["model"], "org/model-x")
        self.assertEqual(call["body"]["temperature"], 0.2)
        self.assertEqual(call["body"]["max_tokens"], 256)
        self.assertNotIn("timeout", call["body"])
        self.assertNotIn("max_output_tokens", call["body"])
        self.assertFalse(call["body"]["stream"])
        self.assertNotIn("response_format", call["body"])
        self.assertEqual(result.provider, "openai")
        self.assertEqual(result.execution_mode, "sync")
        self.assertEqual(result.response_text, '{"translations": []}')
        self.assertEqual(result.parsed, {"translations": []})
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(result.usage_metadata["total_tokens"], 18)

    def test_base_url_already_ending_in_chat_completions_is_kept(self) -> None:
        transport = RecordingTransport(json_response(chat_payload()))
        backend = OpenAICompatibleSyncBackend(
            provider="openai",
            base_url="https://api.example/v1/chat/completions",
            credential_ref={"kind": "none"},
            transport=transport,
        )
        backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(
            transport.calls[0]["url"],
            "https://api.example/v1/chat/completions",
        )

    def test_base_url_without_scheme_is_unsupported(self) -> None:
        backend = OpenAICompatibleSyncBackend(
            provider="openai",
            base_url="api.example.com/v1/chat/completions",
            credential_ref={"kind": "none"},
            transport=RecordingTransport(json_response(chat_payload())),
        )
        with self.assertRaises(SyncBackendError) as captured:
            backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(captured.exception.category, "unsupported_capability")
        self.assertEqual(
            captured.exception.request_metadata["reason"],
            "invalid_base_url",
        )

    def test_base_url_with_userinfo_or_fragment_is_rejected(self) -> None:
        for base_url in (
            "https://user:pass@api.example/v1",
            "https://api.example/v1#fragment",
        ):
            with self.subTest(base_url=base_url):
                backend = OpenAICompatibleSyncBackend(
                    provider="openai",
                    base_url=base_url,
                    credential_ref={"kind": "none"},
                    transport=RecordingTransport(json_response(chat_payload())),
                )
                with self.assertRaises(SyncBackendError) as captured:
                    backend.generate(SyncGenerationRequest(model="m", contents="x"))
                self.assertEqual(
                    captured.exception.category,
                    "unsupported_capability",
                )
                self.assertEqual(
                    captured.exception.request_metadata["reason"],
                    "invalid_base_url",
                )

    def test_base_url_with_query_preserves_query(self) -> None:
        transport = RecordingTransport(json_response(chat_payload()))
        backend = OpenAICompatibleSyncBackend(
            provider="azure",
            base_url=(
                "https://x.example/openai/deployments/d"
                "?api-version=2024-02-01"
            ),
            credential_ref={"kind": "none"},
            transport=transport,
        )
        result = backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(
            transport.calls[0]["url"],
            "https://x.example/openai/deployments/d/chat/completions"
            "?api-version=2024-02-01",
        )
        self.assertEqual(
            result.request_metadata["request_url"],
            "https://x.example/openai/deployments/d/chat/completions",
        )

    def test_message_list_contents_are_preserved(self) -> None:
        transport = RecordingTransport(json_response(chat_payload(content="ok")))
        backend = make_backend(transport)
        backend.generate(
            SyncGenerationRequest(
                model="m",
                contents=[
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": "second"},
                ],
            )
        )
        self.assertEqual(
            transport.calls[0]["body"]["messages"],
            [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "second"},
            ],
        )

    def test_profile_params_override_request_defaults(self) -> None:
        transport = RecordingTransport(json_response(chat_payload()))
        backend = make_backend(transport, params={"temperature": 0.9})
        backend.generate(
            SyncGenerationRequest(
                model="m",
                contents="x",
                config={"temperature": 0.1, "max_output_tokens": 64},
            )
        )
        self.assertEqual(transport.calls[0]["body"]["temperature"], 0.9)
        self.assertEqual(transport.calls[0]["body"]["max_tokens"], 64)
        self.assertNotIn("max_output_tokens", transport.calls[0]["body"])
        self.assertNotIn("timeout", transport.calls[0]["body"])


class StructuredOutputTests(unittest.TestCase):
    schema = {
        "type": "object",
        "properties": {"translations": {"type": "array"}},
    }

    def test_strict_json_schema_mode(self) -> None:
        transport = RecordingTransport(json_response(chat_payload()))
        backend = make_backend(transport, structured_output_mode="strict_json_schema")
        backend.generate(
            SyncGenerationRequest(
                model="m",
                contents="x",
                config={"response_json_schema": self.schema},
            )
        )
        response_format = transport.calls[0]["body"]["response_format"]
        self.assertEqual(response_format["type"], "json_schema")
        self.assertEqual(response_format["json_schema"]["name"], "translations_response")
        self.assertTrue(response_format["json_schema"]["strict"])
        self.assertEqual(response_format["json_schema"]["schema"], self.schema)

    def test_json_object_mode(self) -> None:
        transport = RecordingTransport(json_response(chat_payload()))
        backend = make_backend(transport, structured_output_mode="json_object")
        backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(
            transport.calls[0]["body"]["response_format"],
            {"type": "json_object"},
        )

    def test_prompt_only_mode_sends_no_response_format(self) -> None:
        transport = RecordingTransport(json_response(chat_payload()))
        backend = make_backend(transport, structured_output_mode="prompt_only_json")
        backend.generate(
            SyncGenerationRequest(
                model="m",
                contents="x",
                config={"response_json_schema": self.schema},
            )
        )
        self.assertNotIn("response_format", transport.calls[0]["body"])

    def test_strict_mode_without_schema_is_unsupported(self) -> None:
        backend = make_backend(
            RecordingTransport(json_response(chat_payload())),
            structured_output_mode="strict_json_schema",
        )
        with self.assertRaises(SyncBackendError) as captured:
            backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(captured.exception.category, "unsupported_capability")
        self.assertEqual(
            captured.exception.request_metadata["reason"],
            "missing_response_schema",
        )

    def test_unknown_mode_is_unsupported(self) -> None:
        backend = make_backend(
            RecordingTransport(json_response(chat_payload())),
            structured_output_mode="script_mode",
        )
        with self.assertRaises(SyncBackendError) as captured:
            backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(captured.exception.category, "unsupported_capability")

    def test_safety_settings_fail_closed(self) -> None:
        backend = make_backend(RecordingTransport(json_response(chat_payload())))
        with self.assertRaises(SyncBackendError) as captured:
            backend.generate(
                SyncGenerationRequest(
                    model="m",
                    contents="x",
                    config={"safety_settings": [{"category": "HARM"}]},
                )
            )
        self.assertEqual(captured.exception.category, "unsupported_capability")
        self.assertEqual(
            captured.exception.request_metadata["reason"],
            "gemini_only_option",
        )

    def test_empty_safety_settings_is_ignored(self) -> None:
        transport = RecordingTransport(json_response(chat_payload()))
        backend = make_backend(transport)
        backend.generate(
            SyncGenerationRequest(
                model="m",
                contents="x",
                config={"safety_settings": []},
            )
        )
        self.assertNotIn("safety_settings", transport.calls[0]["body"])


class CredentialAndHeaderTests(unittest.TestCase):
    def test_explicit_api_key_sets_bearer_header(self) -> None:
        transport = RecordingTransport(json_response(chat_payload()))
        backend = make_backend(transport, api_key="secret-key")
        backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(
            header_value(transport.calls[0]["headers"], "Authorization"),
            "Bearer secret-key",
        )

    def test_env_credential_is_resolved(self) -> None:
        transport = RecordingTransport(json_response(chat_payload()))
        backend = make_backend(
            transport,
            credential_ref={"kind": "env", "name": "MY_OPENAI_KEY"},
        )
        with mock.patch.dict(os.environ, {"MY_OPENAI_KEY": "env-key"}):
            backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(
            header_value(transport.calls[0]["headers"], "Authorization"),
            "Bearer env-key",
        )

    def test_missing_env_credential_is_authentication(self) -> None:
        backend = make_backend(
            RecordingTransport(json_response(chat_payload())),
            credential_ref={"kind": "env", "name": "MISSING_OPENAI_KEY"},
        )
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SyncBackendError) as captured:
                backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(captured.exception.category, "authentication")
        self.assertEqual(
            captured.exception.request_metadata["reason"],
            "credential_env_missing",
        )

    def test_keyring_reader_import_failure_is_missing_dependency(self) -> None:
        backend = make_backend(
            RecordingTransport(json_response(chat_payload())),
            credential_ref={"kind": "keyring", "name": "openai"},
        )
        with mock.patch.dict("sys.modules", {"providers.litellm_provider_config": None}):
            with self.assertRaises(SyncBackendError) as captured:
                backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(captured.exception.category, "missing_dependency")
        self.assertEqual(
            captured.exception.request_metadata["reason"],
            "credential_reader_unavailable",
        )

    def test_keyring_reader_error_is_provider_error(self) -> None:
        backend = make_backend(
            RecordingTransport(json_response(chat_payload())),
            credential_ref={"kind": "keyring", "name": "openai"},
        )
        with mock.patch(
            "providers.litellm_provider_config.load_provider_api_key",
            side_effect=RuntimeError("keyring backend exploded"),
        ):
            with self.assertRaises(SyncBackendError) as captured:
                backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(captured.exception.category, "provider_error")
        self.assertEqual(
            captured.exception.request_metadata["reason"],
            "credential_reader_error",
        )

    def test_keyless_credential_sends_no_authorization(self) -> None:
        transport = RecordingTransport(json_response(chat_payload()))
        backend = make_backend(transport, credential_ref={"kind": "none"})
        backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertIsNone(header_value(transport.calls[0]["headers"], "Authorization"))

    def test_extra_headers_are_merged(self) -> None:
        transport = RecordingTransport(json_response(chat_payload()))
        backend = make_backend(
            transport,
            extra_headers={"X-Client-Version": "1.2.3"},
        )
        backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(
            header_value(transport.calls[0]["headers"], "X-Client-Version"),
            "1.2.3",
        )

    def test_non_ascii_extra_header_is_unsupported(self) -> None:
        backend = make_backend(
            RecordingTransport(json_response(chat_payload())),
            extra_headers={"X-Trace": "中文"},
        )
        with self.assertRaises(SyncBackendError) as captured:
            backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(captured.exception.category, "unsupported_capability")
        self.assertEqual(
            captured.exception.request_metadata["reason"],
            "invalid_extra_header",
        )

    def test_extra_headers_cannot_override_authorization(self) -> None:
        transport = RecordingTransport(json_response(chat_payload()))
        backend = make_backend(
            transport,
            api_key="real-key",
            extra_headers={"Authorization": "Bearer attacker"},
        )
        with self.assertRaises(SyncBackendError) as captured:
            backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(captured.exception.category, "unsupported_capability")
        self.assertEqual(
            captured.exception.request_metadata["reason"],
            "sensitive_extra_header",
        )
        self.assertEqual(transport.calls, [])

    def test_extra_headers_reject_crlf(self) -> None:
        backend = make_backend(
            RecordingTransport(json_response(chat_payload())),
            extra_headers={"X-Trace": "value\r\nX-Evil: 1"},
        )
        with self.assertRaises(SyncBackendError) as captured:
            backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(captured.exception.category, "unsupported_capability")
        self.assertEqual(
            captured.exception.request_metadata["reason"],
            "invalid_extra_header",
        )


class ResponseAndErrorTests(unittest.TestCase):
    def test_reasoning_is_not_mixed_into_final_text(self) -> None:
        transport = RecordingTransport(
            json_response(
                chat_payload(
                    content='{"translations": []}',
                    reasoning="internal chain",
                )
            )
        )
        result = make_backend(transport).generate(
            SyncGenerationRequest(model="m", contents="x")
        )
        self.assertEqual(result.response_text, '{"translations": []}')
        self.assertTrue(result.output_diagnostics["reasoning_present"])
        self.assertEqual(result.output_diagnostics["reasoning_chars"], len("internal chain"))

    def test_content_parts_are_joined(self) -> None:
        payload = chat_payload()
        payload["choices"][0]["message"]["content"] = [
            {"type": "text", "text": "part-a"},
            {"type": "text", "text": "part-b"},
        ]
        transport = RecordingTransport(json_response(payload))
        result = make_backend(transport).generate(
            SyncGenerationRequest(model="m", contents="x")
        )
        self.assertEqual(result.response_text, "part-apart-b")

    def test_http_errors_map_to_shared_categories(self) -> None:
        cases = (
            (401, b'{"error": "bad key"}', "authentication"),
            (429, b'{"error": "slow down"}', "rate_limit"),
            (503, b'{"error": "down"}', "service_unavailable"),
        )
        for status, body, expected in cases:
            with self.subTest(status=status):
                backend = make_backend(
                    RecordingTransport(HTTPResponse(status, {}, body))
                )
                with self.assertRaises(SyncBackendError) as captured:
                    backend.generate(SyncGenerationRequest(model="m", contents="x"))
                self.assertEqual(captured.exception.category, expected)

    def test_structured_output_rejection_is_unsupported(self) -> None:
        backend = make_backend(
            RecordingTransport(
                HTTPResponse(
                    400,
                    {},
                    b'{"error": "response_format json_schema is not supported"}',
                )
            ),
            structured_output_mode="strict_json_schema",
        )
        with self.assertRaises(SyncBackendError) as captured:
            backend.generate(
                SyncGenerationRequest(
                    model="m",
                    contents="x",
                    config={"response_json_schema": {"type": "object"}},
                )
            )
        self.assertEqual(captured.exception.category, "unsupported_capability")
        self.assertEqual(
            captured.exception.request_metadata["reason"],
            "structured_output_unsupported",
        )

    def test_timeout_is_classified(self) -> None:
        backend = make_backend(
            RecordingTransport(error=TimeoutError("timed out"))
        )
        with self.assertRaises(SyncBackendError) as captured:
            backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(captured.exception.category, "timeout")

    def test_transient_transport_errors_are_service_unavailable(self) -> None:
        cases = (
            ("remote_disconnected", http.client.RemoteDisconnected("closed")),
            ("incomplete_read", http.client.IncompleteRead(b"partial", 10)),
            ("connection_reset", ConnectionResetError("reset")),
            ("url_connection_reset", urllib.error.URLError(ConnectionResetError("reset"))),
        )
        for label, err in cases:
            with self.subTest(case=label):
                backend = make_backend(RecordingTransport(error=err))
                with self.assertRaises(SyncBackendError) as captured:
                    backend.generate(SyncGenerationRequest(model="m", contents="x"))
                self.assertEqual(captured.exception.category, "service_unavailable")
                self.assertEqual(
                    captured.exception.request_metadata["reason"],
                    "transport_error",
                )

    def test_url_error_timeout_and_ssl_cert_error_categories(self) -> None:
        timeout_backend = make_backend(
            RecordingTransport(error=urllib.error.URLError(socket.timeout("timed out")))
        )
        with self.assertRaises(SyncBackendError) as timeout_err:
            timeout_backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(timeout_err.exception.category, "timeout")

        ssl_err = ssl.SSLCertVerificationError("certificate verify failed")
        ssl_backend = make_backend(
            RecordingTransport(error=urllib.error.URLError(ssl_err))
        )
        with self.assertRaises(SyncBackendError) as captured_ssl:
            ssl_backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(captured_ssl.exception.category, "provider_error")

        direct_ssl_backend = make_backend(RecordingTransport(error=ssl_err))
        with self.assertRaises(SyncBackendError) as captured_direct_ssl:
            direct_ssl_backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(captured_direct_ssl.exception.category, "provider_error")

    def test_stream_mode_assembles_sse_chunks_and_usage(self) -> None:
        sse_body = "\n".join([
            ": keep-alive",
            'data: {"id":"req-sse-1","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"Think "},"finish_reason":null}]}',
            'data: {"id":"req-sse-1","choices":[{"index":0,"delta":{"reasoning_content":"hard."},"finish_reason":null}]}',
            'data: {"id":"req-sse-1","choices":[{"index":0,"delta":{"content":"{\\"translations\\": "},"finish_reason":null}]}',
            'data: {"id":"req-sse-1","choices":[{"index":0,"delta":{"content":"[]}"},"finish_reason":null}]}',
            'data: {"id":"req-sse-1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
            'data: {"id":"req-sse-1","choices":[],"usage":{"prompt_tokens":15,"completion_tokens":12,"total_tokens":27,"completion_tokens_details":{"reasoning_tokens":7}}}',
            "data: [DONE]",
            "",
        ]).encode("utf-8")
        transport = RecordingTransport(
            HTTPResponse(200, {"Content-Type": "text/event-stream; charset=utf-8"}, sse_body)
        )
        backend = make_backend(transport, params={"stream": True})
        result = backend.generate(SyncGenerationRequest(model="m", contents="x"))

        call = transport.calls[0]
        self.assertTrue(call["body"]["stream"])
        self.assertEqual(call["body"]["stream_options"], {"include_usage": True})
        self.assertEqual(header_value(call["headers"], "Accept"), "text/event-stream")
        self.assertEqual(result.response_text, '{"translations": []}')
        self.assertEqual(result.parsed, {"translations": []})
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(result.request_metadata["response_id"], "req-sse-1")
        self.assertTrue(result.output_diagnostics["reasoning_present"])
        self.assertEqual(result.output_diagnostics["reasoning_chars"], len("Think hard."))
        self.assertEqual(result.usage_metadata["total_tokens"], 27)
        self.assertEqual(
            result.usage_metadata["completion_tokens_details"]["reasoning_tokens"],
            7,
        )

    def test_stream_mode_incomplete_stream_is_service_unavailable(self) -> None:
        sse_body = "\n".join([
            'data: {"id":"req-sse-2","choices":[{"index":0,"delta":{"content":"{\\"translations\\":"},"finish_reason":null}]}',
            "",
        ]).encode("utf-8")
        transport = RecordingTransport(
            HTTPResponse(200, {"Content-Type": "text/event-stream"}, sse_body)
        )
        backend = make_backend(transport, params={"stream": True})
        with self.assertRaises(SyncBackendError) as captured:
            backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(captured.exception.category, "service_unavailable")
        self.assertEqual(captured.exception.request_metadata["reason"], "incomplete_stream")

    def test_stream_mode_mid_stream_error_is_classified(self) -> None:
        sse_body = "\n".join([
            'data: {"error":{"code":503,"message":"overloaded"}}',
            "data: [DONE]",
            "",
        ]).encode("utf-8")
        transport = RecordingTransport(
            HTTPResponse(200, {"Content-Type": "text/event-stream"}, sse_body)
        )
        backend = make_backend(transport, params={"stream": True})
        with self.assertRaises(SyncBackendError) as captured:
            backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(captured.exception.category, "service_unavailable")
        self.assertEqual(captured.exception.request_metadata["reason"], "stream_error")

    def test_invalid_stream_option_is_unsupported(self) -> None:
        transport = RecordingTransport(json_response(chat_payload()))
        backend = make_backend(transport, params={"stream": "yes"})
        with self.assertRaises(SyncBackendError) as captured:
            backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(captured.exception.category, "unsupported_capability")
        self.assertEqual(captured.exception.request_metadata["reason"], "invalid_stream_option")
        self.assertEqual(transport.calls, [])

    def test_default_transport_stops_reading_sse_at_done(self) -> None:
        class FakeSSEResponse:
            status = 200
            headers = {"Content-Type": "text/event-stream"}

            def __init__(self) -> None:
                self._lines = [
                    b'data: {"id":"1","choices":[{"delta":{"content":"ok"}}]}\n',
                    b"data: [DONE]\n",
                    b'data: {"should":"not-be-read"}\n',
                ]
                self.reads = 0

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def readline(self) -> bytes:
                if self.reads >= len(self._lines):
                    return b""
                line = self._lines[self.reads]
                self.reads += 1
                return line

            def read(self) -> bytes:
                raise AssertionError("read() must not be called for SSE responses")

        fake = FakeSSEResponse()
        with mock.patch("urllib.request.urlopen", return_value=fake):
            resp = _default_transport(
                mock.sentinel.request,
                30,
            )
        self.assertEqual(resp.status, 200)
        self.assertEqual(fake.reads, 2)
        self.assertIn(b"data: [DONE]", resp.body)
        self.assertNotIn(b"should", resp.body)

    def test_invalid_json_response_is_invalid_response(self) -> None:
        backend = make_backend(
            RecordingTransport(HTTPResponse(200, {}, b"not json"))
        )
        with self.assertRaises(SyncBackendError) as captured:
            backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(captured.exception.category, "invalid_response")
        self.assertEqual(
            captured.exception.request_metadata["reason"],
            "response_not_json",
        )

    def test_missing_choices_is_invalid_response(self) -> None:
        backend = make_backend(RecordingTransport(json_response({"id": "x"})))
        with self.assertRaises(SyncBackendError) as captured:
            backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(captured.exception.category, "invalid_response")

    def test_empty_content_is_invalid_response(self) -> None:
        backend = make_backend(
            RecordingTransport(json_response(chat_payload(content="")))
        )
        with self.assertRaises(SyncBackendError) as captured:
            backend.generate(SyncGenerationRequest(model="m", contents="x"))
        self.assertEqual(captured.exception.category, "invalid_response")
        self.assertEqual(
            captured.exception.request_metadata["reason"],
            "empty_response_text",
        )


class AsyncWrapperTests(unittest.TestCase):
    def test_generate_async_propagates_cancellation(self) -> None:
        release = threading.Event()

        def blocking_transport(_request, _timeout):
            release.wait(timeout=2)
            return json_response(chat_payload())

        backend = make_backend(blocking_transport)

        async def cancel_running_request():
            task = asyncio.create_task(
                backend.generate_async(
                    SyncGenerationRequest(model="m", contents="x")
                )
            )
            await asyncio.sleep(0.01)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        try:
            asyncio.run(cancel_running_request())
        finally:
            release.set()

    def test_generate_async_returns_the_same_result(self) -> None:
        transport = RecordingTransport(json_response(chat_payload()))
        backend = make_backend(transport)
        result = asyncio.run(
            backend.generate_async(SyncGenerationRequest(model="m", contents="x"))
        )
        self.assertEqual(result.response_text, '{"translations": []}')
        self.assertEqual(len(transport.calls), 1)


class ReasoningEffortMockServerTests(unittest.TestCase):
    """End-to-end local HTTP assertions for optional reasoning_effort (#735)."""

    def _start_server(self, handler_fn):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        captured: list[dict] = []

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, _format, *_args):
                return

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                captured.append(body)
                status, content_type, data = handler_fn(body)
                raw = data.encode("utf-8") if isinstance(data, str) else json.dumps(data).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}/v1", captured

    def test_omitted_low_high_and_stream_sse_request_bodies_and_diagnostics(self) -> None:
        def handler(body):
            effort = body.get("reasoning_effort")
            if body.get("stream"):
                chunks = [
                    {
                        "id": "sse-1",
                        "reasoning_effort": effort,
                        "choices": [{"delta": {"content": '{"translations": []}', "reasoning_content": "SECRET_TRACE"}}],
                    },
                    {
                        "id": "sse-1",
                        "choices": [{"delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 9, "total_tokens": 14},
                    },
                ]
                sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                return 200, "text/event-stream", sse
            payload = chat_payload(reasoning="PRIVATE_REASONING_BODY")
            if effort == "high":
                payload["reasoning_effort"] = "high"
            return 200, "application/json", payload

        base_url, captured = self._start_server(handler)

        # 1. Omitted (legacy default) must NOT add reasoning_effort.
        omitted = OpenAICompatibleSyncBackend(
            provider="custom",
            base_url=base_url,
            credential_ref={"kind": "none"},
            api_key="sk-secret-value-never-logged",
        )
        res_default = omitted.generate(SyncGenerationRequest(model="gpt-5-mini", contents="hi"))
        self.assertNotIn("reasoning_effort", captured[-1])
        self.assertEqual(res_default.request_metadata["reasoning_effort_requested"], None)
        self.assertEqual(res_default.request_metadata["reasoning_effort_verification_status"], "server_default_unreported")
        self.assertNotIn("PRIVATE_REASONING_BODY", json.dumps(res_default.output_diagnostics))
        self.assertNotIn("PRIVATE_REASONING_BODY", json.dumps(res_default.request_metadata))
        self.assertNotIn("sk-secret-value-never-logged", json.dumps(res_default.request_metadata))

        # 2. Low sent, server does not echo -> unverified_by_server.
        low = OpenAICompatibleSyncBackend(
            provider="custom",
            base_url=base_url,
            credential_ref={"kind": "none"},
            params={"reasoning_effort": "low"},
        )
        res_low = low.generate(SyncGenerationRequest(model="gpt-5-mini", contents="hi"))
        self.assertEqual(captured[-1]["reasoning_effort"], "low")
        self.assertEqual(res_low.request_metadata["reasoning_effort_requested"], "low")
        self.assertIsNone(res_low.request_metadata["reasoning_effort_verified"])
        self.assertEqual(res_low.request_metadata["reasoning_effort_verification_status"], "unverified_by_server")

        for level in ("low", "high", "max"):
            backend = OpenAICompatibleSyncBackend(
                provider="deepseek", base_url=base_url, credential_ref={"kind": "none"},
                params={"reasoning_effort": level},
            )
            backend.generate(SyncGenerationRequest(model="deepseek-v4.1-flash", contents="hi"))
            self.assertEqual(captured[-1]["reasoning_effort"], level)

        # 3. High sent, server echoes -> verified.
        high = OpenAICompatibleSyncBackend(
            provider="custom",
            base_url=base_url,
            credential_ref={"kind": "none"},
            params={"reasoning_effort": "high"},
        )
        res_high = high.generate(SyncGenerationRequest(model="gpt-5-mini", contents="hi"))
        self.assertEqual(captured[-1]["reasoning_effort"], "high")
        self.assertEqual(res_high.request_metadata["reasoning_effort_verified"], "high")
        self.assertEqual(res_high.request_metadata["reasoning_effort_verification_status"], "verified")

        # 4. Streaming SSE JSON preserves echoed effort and hides reasoning body.
        stream_backend = OpenAICompatibleSyncBackend(
            provider="custom",
            base_url=base_url,
            credential_ref={"kind": "none"},
            params={"reasoning_effort": "low", "stream": True},
        )
        res_stream = stream_backend.generate(SyncGenerationRequest(model="gpt-5-mini", contents="hi"))
        self.assertEqual(captured[-1]["reasoning_effort"], "low")
        self.assertTrue(captured[-1]["stream"])
        self.assertEqual(res_stream.request_metadata["reasoning_effort_verified"], "low")
        self.assertEqual(res_stream.request_metadata["reasoning_effort_verification_status"], "verified")
        self.assertNotIn("SECRET_TRACE", json.dumps(res_stream.output_diagnostics))

    def test_invalid_and_server_rejected_reasoning_effort_fail_closed(self) -> None:
        base_url, captured = self._start_server(
            lambda _body: (400, "application/json", {"error": {"message": "Unknown parameter: reasoning_effort"}})
        )

        # Invalid value rejected before hitting HTTP server.
        invalid = OpenAICompatibleSyncBackend(
            provider="custom",
            base_url=base_url,
            credential_ref={"kind": "none"},
            params={"reasoning_effort": "turbo"},
        )
        with self.assertRaises(SyncBackendError) as ctx_invalid:
            invalid.generate(SyncGenerationRequest(model="gpt-5-mini", contents="hi"))
        self.assertEqual(ctx_invalid.exception.category, "unsupported_capability")
        self.assertEqual(ctx_invalid.exception.request_metadata["reason"], "invalid_reasoning_effort")
        self.assertEqual(captured, [])

        from providers.openai_compatible_contract import validate_reasoning_effort

        for level in ("low", "high", "max"):
            assessment = validate_reasoning_effort(
                level, base_url="https://api.deepseek.com/v1", model="deepseek-v4.1-flash",
            )
            self.assertTrue(assessment.valid)
            self.assertEqual(assessment.verification_status, "unverified_by_server")
        self.assertFalse(validate_reasoning_effort("none", provider="deepseek").valid)
        self.assertFalse(validate_reasoning_effort("max", provider="openai").valid)

        # Server 400 rejecting reasoning_effort is classified without silent retry/downgrade.
        valid_param = OpenAICompatibleSyncBackend(
            provider="custom",
            base_url=base_url,
            credential_ref={"kind": "none"},
            params={"reasoning_effort": "low"},
        )
        with self.assertRaises(SyncBackendError) as ctx_http:
            valid_param.generate(SyncGenerationRequest(model="gpt-5-mini", contents="hi"))
        self.assertEqual(len(captured), 1)
        self.assertEqual(ctx_http.exception.category, "unsupported_capability")
        self.assertEqual(ctx_http.exception.request_metadata["reason"], "reasoning_effort_unsupported")

    def test_benchmark_script_runs_offline(self) -> None:
        from scripts import benchmark_reasoning_effort_keywords as bench

        report = bench.run_comparison()
        self.assertEqual(report["mode"], "local_mock_simulation")
        self.assertFalse(report["request_assertions"][0]["has_reasoning_effort"])
        self.assertEqual(report["request_assertions"][1]["reasoning_effort"], "low")
        self.assertEqual(report["profiles"]["low"]["missed_terms"], [])


if __name__ == "__main__":
    unittest.main()
