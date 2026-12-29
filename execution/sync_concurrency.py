"""Shared bounded concurrency, cooldown, and cancellation coordinator (#737).

Used by both the synchronous keyword checkpoint runner and the durable Sync
executor so parallel requests share rate-limit cooldowns, throttle down on
429/Retry-After/timeout/partial failures, and drain cleanly on cancellation.
"""
from __future__ import annotations

from contextlib import contextmanager
from email.utils import parsedate_to_datetime
import math
import threading
import time
from typing import Callable, Mapping


DEFAULT_KEYWORD_MAX_IN_FLIGHT = 1
DEFAULT_MV_MAX_IN_FLIGHT = 1
MAX_SAFE_CONCURRENCY_LIMIT = 32


def validate_concurrency_limit(
    value: object,
    *,
    field_name: str = 'max_in_flight',
    minimum: int = 1,
    maximum: int = MAX_SAFE_CONCURRENCY_LIMIT,
) -> int:
    """Validate an integer concurrency cap and reject booleans or out-of-range values."""
    if isinstance(value, bool) or type(value) is not int:
        raise ValueError(f'{field_name} must be an integer from {minimum} to {maximum}.')
    if not minimum <= value <= maximum:
        raise ValueError(f'{field_name} must be an integer from {minimum} to {maximum}.')
    return value


def parse_retry_after_seconds(
    value: object,
    *,
    now: float | None = None,
    cap_seconds: float = 60.0,
) -> float | None:
    """Parse an HTTP ``Retry-After`` header value into bounded non-negative seconds."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        try:
            dt = parsedate_to_datetime(text)
        except (TypeError, ValueError, OverflowError):
            return None
        current = time.time() if now is None else float(now)
        seconds = dt.timestamp() - current
    if math.isnan(seconds) or math.isinf(seconds):
        return None
    return min(max(0.0, seconds), max(0.0, float(cap_seconds)))


class SharedConcurrencyGate:
    """Thread-safe adaptive gate for bounded in-flight provider requests.

    Starts at ``max_in_flight``. A 429/rate-limit immediately drops the
    effective limit to 1 and sets a shared cooldown (honoring ``Retry-After``
    when provided). Timeouts, transient server errors, and partial failures
    halve the effective limit to prevent retry storms. Consecutive successes
    gradually restore capacity back up to ``max_in_flight``.
    """

    def __init__(
        self,
        max_in_flight: int = 1,
        *,
        clock: Callable[[], float] = time.monotonic,
        base_cooldown_seconds: float = 0.5,
        cap_cooldown_seconds: float = 60.0,
    ) -> None:
        self.max_in_flight = validate_concurrency_limit(max_in_flight)
        self._clock = clock
        self._base_cooldown = max(0.0, float(base_cooldown_seconds))
        self._cap_cooldown = max(self._base_cooldown, float(cap_cooldown_seconds))
        self._lock = threading.RLock()
        self._slots = threading.Condition(self._lock)
        self._active_calls = 0
        self._effective_limit = self.max_in_flight
        self._cooldown_until = 0.0
        self._consecutive_successes = 0
        self._consecutive_rate_limits = 0
        self._cancelled = False
        self._cancel_reason = ''
        self._peak_in_flight = 0
        self._rate_limit_events = 0
        self._timeout_events = 0
        self._throttle_events = 0
        self._partial_failure_events = 0

    @property
    def effective_limit(self) -> int:
        with self._lock:
            return self._effective_limit

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    @property
    def cancel_reason(self) -> str:
        with self._lock:
            return self._cancel_reason

    def record_in_flight(self, count: int) -> None:
        """Track the peak observed simultaneous in-flight request count."""
        with self._lock:
            if count > self._peak_in_flight:
                self._peak_in_flight = int(count)

    def can_dispatch(self, in_flight: int) -> tuple[bool, float]:
        """Return ``(allowed, wait_seconds)`` before launching another request."""
        with self._lock:
            if self._cancelled:
                return False, 0.0
            now = self._clock()
            if now < self._cooldown_until:
                return False, self._cooldown_until - now
            if in_flight >= self._effective_limit:
                return False, 0.0
            return True, 0.0

    @contextmanager
    def request_slot(self):
        """Admit individual calls, including retries inside an existing worker.

        Waiting workers do not occupy a slot when a throttle lowers the limit.
        A cancelled waiter yields False before any checkpoint dispatch marker.
        """
        with self._slots:
            while not self._cancelled:
                allowed, delay = self.can_dispatch(self._active_calls)
                if allowed:
                    break
                self._slots.wait(timeout=delay or None)
            admitted = not self._cancelled
            if admitted:
                self._active_calls += 1
                self.record_in_flight(self._active_calls)
        try:
            yield admitted
        finally:
            if admitted:
                with self._slots:
                    self._active_calls -= 1
                    self._slots.notify_all()

    def available_slots(self, in_flight: int) -> int:
        """Return how many new dispatches are allowed right now."""
        allowed, _wait = self.can_dispatch(in_flight)
        if not allowed:
            return 0
        with self._lock:
            return max(0, self._effective_limit - in_flight)

    def on_rate_limit(self, retry_after_seconds: float | None = None) -> float:
        """Throttle immediately to 1 in-flight request and enter shared cooldown."""
        with self._lock:
            self._rate_limit_events += 1
            self._consecutive_rate_limits += 1
            self._consecutive_successes = 0
            if self._effective_limit > 1:
                self._throttle_events += 1
            self._effective_limit = 1
            if retry_after_seconds is not None:
                delay = min(max(0.0, float(retry_after_seconds)), self._cap_cooldown)
            else:
                delay = min(
                    self._cap_cooldown,
                    self._base_cooldown * (2 ** (self._consecutive_rate_limits - 1)),
                )
            until = self._clock() + delay
            if until > self._cooldown_until:
                self._cooldown_until = until
            return delay

    def on_timeout_or_transient(self, *, cooldown_seconds: float | None = None) -> float:
        """Halve effective concurrency and apply a short shared pacing cooldown."""
        with self._lock:
            self._timeout_events += 1
            self._consecutive_successes = 0
            new_limit = max(1, self._effective_limit // 2)
            if new_limit < self._effective_limit:
                self._throttle_events += 1
            self._effective_limit = new_limit
            delay = (
                self._base_cooldown
                if cooldown_seconds is None
                else min(max(0.0, float(cooldown_seconds)), self._cap_cooldown)
            )
            until = self._clock() + delay
            if until > self._cooldown_until:
                self._cooldown_until = until
            return delay

    def on_partial_failure(self) -> None:
        """Reduce concurrency on partial contract failures to avoid amplifying errors."""
        with self._lock:
            self._partial_failure_events += 1
            self._consecutive_successes = 0
            new_limit = max(1, self._effective_limit // 2)
            if new_limit < self._effective_limit:
                self._throttle_events += 1
            self._effective_limit = new_limit

    def on_success(self) -> None:
        """Gradually recover concurrency back toward ``max_in_flight``."""
        with self._lock:
            self._consecutive_rate_limits = 0
            if self._effective_limit >= self.max_in_flight:
                return
            if self._clock() < self._cooldown_until:
                return
            self._consecutive_successes += 1
            threshold = max(2, self._effective_limit)
            if self._consecutive_successes >= threshold:
                self._effective_limit = min(self.max_in_flight, self._effective_limit + 1)
                self._consecutive_successes = 0

    def request_cancel(self, reason: str = '') -> None:
        """Stop all new dispatches immediately while allowing in-flight cleanup."""
        with self._lock:
            self._cancelled = True
            self._slots.notify_all()
            if reason and not self._cancel_reason:
                self._cancel_reason = str(reason)

    def snapshot(self) -> dict[str, int | bool | str]:
        """Return safe diagnostic counters for logs, manifests, and tests."""
        with self._lock:
            return {
                'max_in_flight': self.max_in_flight,
                'effective_limit': self._effective_limit,
                'peak_in_flight': self._peak_in_flight,
                'rate_limit_events': self._rate_limit_events,
                'timeout_events': self._timeout_events,
                'throttle_events': self._throttle_events,
                'partial_failure_events': self._partial_failure_events,
                'cancelled': self._cancelled,
                'cancel_reason': self._cancel_reason,
            }


def strip_mv_concurrency_for_digest(config: Mapping[str, object]) -> dict[str, object]:
    """Return a copy of config without runtime-only frozen concurrency/budget fields.

    Runtime concurrency and run-level attempt/time caps are frozen in SQLite
    ``policy_json`` at start time, so changing them later must not invalidate
    resume freshness or derive reuse for an already-frozen MV run.
    """
    copied = dict(config or {})
    mv_section = copied.get('rpgmaker_mv')
    mv_runtime_keys = ('max_in_flight', 'max_total_attempts_per_run', 'max_elapsed_seconds')
    if isinstance(mv_section, Mapping) and any(key in mv_section for key in mv_runtime_keys):
        cleaned_mv = {k: v for k, v in mv_section.items() if k not in mv_runtime_keys}
        copied['rpgmaker_mv'] = cleaned_mv
    sync_section = copied.get('sync')
    sync_runtime_keys = ('max_total_attempts_per_run', 'max_elapsed_seconds')
    if isinstance(sync_section, Mapping) and any(key in sync_section for key in sync_runtime_keys):
        cleaned_sync = {k: v for k, v in sync_section.items() if k not in sync_runtime_keys}
        copied['sync'] = cleaned_sync
    return copied
