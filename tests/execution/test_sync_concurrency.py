"""Unit tests for the shared bounded concurrency coordinator (#737)."""
from __future__ import annotations

import unittest

from execution.sync_concurrency import (
    DEFAULT_KEYWORD_MAX_IN_FLIGHT,
    DEFAULT_MV_MAX_IN_FLIGHT,
    SharedConcurrencyGate,
    parse_retry_after_seconds,
    strip_mv_concurrency_for_digest,
    validate_concurrency_limit,
)


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class SyncConcurrencyTests(unittest.TestCase):
    def test_defaults_and_validation(self) -> None:
        self.assertEqual(DEFAULT_KEYWORD_MAX_IN_FLIGHT, 1)
        self.assertEqual(DEFAULT_MV_MAX_IN_FLIGHT, 1)
        self.assertEqual(validate_concurrency_limit(1), 1)
        self.assertEqual(validate_concurrency_limit(4), 4)
        for bad in (0, -1, 33, True, False, '2', 2.0, None):
            with self.assertRaises(ValueError):
                validate_concurrency_limit(bad)

    def test_parse_retry_after_seconds(self) -> None:
        self.assertIsNone(parse_retry_after_seconds(None))
        self.assertIsNone(parse_retry_after_seconds(''))
        self.assertIsNone(parse_retry_after_seconds('invalid'))
        self.assertEqual(parse_retry_after_seconds('5'), 5.0)
        self.assertEqual(parse_retry_after_seconds('999', cap_seconds=60.0), 60.0)
        self.assertEqual(parse_retry_after_seconds('-3'), 0.0)

    def test_rate_limit_timeout_recovery_and_cancel(self) -> None:
        clock = FakeClock()
        gate = SharedConcurrencyGate(4, clock=clock, base_cooldown_seconds=1.0, cap_cooldown_seconds=10.0)
        self.assertEqual(gate.available_slots(0), 4)
        self.assertEqual(gate.available_slots(2), 2)

        delay = gate.on_rate_limit(3.0)
        self.assertEqual(delay, 3.0)
        self.assertEqual(gate.effective_limit, 1)
        allowed, wait_s = gate.can_dispatch(0)
        self.assertFalse(allowed)
        self.assertAlmostEqual(wait_s, 3.0)

        # Completions from in-flight peers during an active cooldown must not lift the throttle.
        gate.on_success()
        gate.on_success()
        self.assertEqual(gate.effective_limit, 1)

        clock.advance(3.1)
        self.assertEqual(gate.available_slots(0), 1)
        gate.on_success()
        gate.on_success()
        self.assertEqual(gate.effective_limit, 2)

        gate.on_timeout_or_transient()
        self.assertEqual(gate.effective_limit, 1)

        gate.request_cancel('user_stop')
        self.assertTrue(gate.cancelled)
        self.assertEqual(gate.available_slots(0), 0)
        snap = gate.snapshot()
        self.assertEqual(snap['rate_limit_events'], 1)
        self.assertEqual(snap['timeout_events'], 1)
        self.assertEqual(snap['cancel_reason'], 'user_stop')

    def test_strip_mv_concurrency_for_digest_is_non_destructive(self) -> None:
        original = {'rpgmaker_mv': {'source_root': 'src', 'max_in_flight': 4}, 'engine': 'rpgmaker_mv'}
        stripped = strip_mv_concurrency_for_digest(original)
        self.assertNotIn('max_in_flight', stripped['rpgmaker_mv'])
        self.assertEqual(original['rpgmaker_mv']['max_in_flight'], 4)
        baseline = {'rpgmaker_mv': {'source_root': 'src'}, 'engine': 'rpgmaker_mv'}
        self.assertEqual(stripped, baseline)


if __name__ == '__main__':
    unittest.main()
