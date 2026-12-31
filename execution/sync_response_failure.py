"""Safe diagnostics for durable Sync JSON receipts and offline inspection."""

import json
import math
from collections.abc import Mapping

from providers.model_usage_ledger import (
    extract_provider_usage, normalize_usage_metadata, response_budget_diagnostics,
)

_DECODE_REASONS = {'response.invalid_json', 'response.empty_response', 'response.truncated_output'}
_LABELS = {
    'invalid_json': '响应 JSON 解析失败',
    'empty_response': '响应正文为空',
    'truncated_output': '供应商报告输出截断',
    'transport': '传输失败，调用结果未知',
    'legacy_decode': '历史 JSON 解码异常，失败阶段未知',
    'valid_json': '本地回执可解析为 JSON，尚未验证译文',
}


def _mapping(value):
    return value if isinstance(value, Mapping) else {}


def _first(rows):
    return _mapping(rows[0]) if isinstance(rows, list) and rows else {}


def receipt_usage(result):
    """Keep counters and costs, never arbitrary provider metadata in failed exports."""
    usage = _mapping(result.get('usage_metadata')) or extract_provider_usage(result.get('response_payload'))
    safe = {key: value for key, value in normalize_usage_metadata(usage).items()
            if value is not None and not isinstance(value, bool)}
    for key in ('cost', 'actual_cost', 'estimated_cost'):
        try:
            cost = float(usage.get(key))
        except (ValueError, TypeError, OverflowError):
            continue
        if math.isfinite(cost) and cost >= 0:
            safe[key] = cost
    for key in ('actual_cost_currency', 'estimated_cost_currency'):
        currency = usage.get(key)
        if isinstance(currency, str) and len(currency) == 3 and currency.isascii() and currency.isalpha():
            safe[key] = currency
    return safe


def finish_reason(payload, explicit=None):
    """Allow only recognized provider stop codes in public diagnostics."""
    payload = _mapping(payload)
    inner = _mapping(payload.get('response')) or payload
    candidate = _first(inner.get('candidates'))
    value = str(explicit or inner.get('finish_reason') or inner.get('finishReason')
                or _first(inner.get('choices')).get('finish_reason')
                or candidate.get('finishReason') or candidate.get('finish_reason') or '')
    if value.upper() in {
        'STOP', 'END_TURN', 'LENGTH', 'MAX_TOKENS', 'MAX_TOKEN', 'TOKEN_LIMIT',
        'OUTPUT_TOKEN_LIMIT', 'SAFETY', 'RECITATION', 'CONTENT_FILTER', 'OTHER',
    }:
        return value
    return 'unknown'


def decode_response(text, finish):
    """Parse strictly without stripping fences or inferring truncation from EOF."""
    position = None
    if not text.strip():
        kind = 'empty_response'
    else:
        try:
            return json.loads(text), None
        except json.JSONDecodeError as exc:
            position = exc.pos
        except (ValueError, RecursionError):
            pass
        kind = 'invalid_json'
    truncated = response_budget_diagnostics(
        response_text=text, finish_reason=finish, usage_metadata=None,
    )['truncated']
    return None, {
        'kind': 'truncated_output' if truncated else kind,
        'finish_reason': finish,
        'response_chars': len(text),
        'parse_position': position,
        'truncated': True if truncated else None,
    }


def _local_text(payload):
    inner = _mapping(payload.get('response')) or payload
    message = _mapping(_first(inner.get('choices')).get('message'))
    for text in (inner.get('response_text'), inner.get('text'), message.get('content')):
        if isinstance(text, str):
            return text
    content = _mapping(_first(inner.get('candidates')).get('content'))
    parts = content.get('parts')
    if isinstance(parts, list):
        texts = [part['text'] for part in parts if isinstance(part, Mapping)
                 and not part.get('thought') and isinstance(part.get('text'), str)]
        if texts:
            return ''.join(texts)
    return None


def _stored(raw):
    try:
        return _mapping(json.loads(raw or '{}'))
    except (ValueError, RecursionError, TypeError):
        return {}


def inspect_failure(attempt):
    """Reparse existing local receipts without mutating attempts, winners or usage."""
    reason = attempt['error_reason_code']
    if reason == 'provider.transport_unknown':
        return {'kind': 'transport', 'reparse': 'unavailable'}
    legacy = (attempt['error_category'] == 'unknown_provider'
              and _stored(attempt['error_safe_details_json']).get('exception_type') == 'JSONDecodeError')
    if not legacy and attempt['error_category'] != 'invalid_structured_response':
        return None
    payload = _stored(attempt['response_payload_json'])
    text = _local_text(payload)
    if text is not None:
        _, error = decode_response(text, finish_reason(payload))
        if error:
            return dict(error, reparse='failed')
        if legacy or reason in _DECODE_REASONS:
            return {'kind': 'valid_json', 'reparse': 'parsed'}
    if legacy:
        return {'kind': 'legacy_decode', 'reparse': 'unavailable'}
    if reason not in _DECODE_REASONS:
        return None
    details = _stored(attempt['contract_diagnostics_json'])
    return {
        'kind': reason.split('.')[1],
        'reparse': 'unavailable',
        'finish_reason': finish_reason(details),
        'truncated': True if details.get('truncated') is True else None,
        **{key: details.get(key) if type(details.get(key)) is int else None
           for key in ('response_chars', 'parse_position')},
    }


def failure_lines(snapshot):
    """Use identical recovery guidance in CLI text and GUI facts."""
    for row in snapshot.get('response_failures') or ():
        if not isinstance(row, Mapping):
            continue
        label = _LABELS.get(row.get('kind'))
        if not label:
            continue
        replay = {
            'failed': '本地只读重解析失败',
            'parsed': '本地只读重解析成功',
            'unavailable': '缺少可重解析的原始正文',
        }.get(row.get('reparse'), '重解析状态未知')
        yield f'{label}（{replay}）。请先核对供应商计费和输出限制，再决定是否新建任务重试。'
