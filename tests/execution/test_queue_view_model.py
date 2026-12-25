"""Unit tests for the shared Qt-free queue view model (#721)."""
from __future__ import annotations

import math
import unittest

from execution import queue_view_model as qvm


def _make_item(
    item_id: str,
    *,
    position: int = 0,
    status: str = "pending",
    current_stage: str = "prepare",
    stages: list[dict] | None = None,
    valid_translations: dict | None = None,
    check_conclusion: dict | None = None,
    quality_warnings: dict | None = None,
) -> dict:
    return {
        "item_id": item_id,
        "position": position,
        "project_id": item_id,
        "project_key": item_id,
        "project_name": f"Name-{item_id}",
        "project_root": f"/tmp/{item_id}",
        "status": status,
        "current_stage": current_stage,
        "readiness": "ready" if status == "succeeded" else "",
        "readiness_reason": "",
        "active_run_id": "run-123" if valid_translations else "",
        "bound_run_id": "",
        "error_code": "",
        "error_message": "",
        "stages": stages or [],
        "valid_translations": valid_translations or {},
        "check_conclusion": check_conclusion or {},
        "quality_warnings": quality_warnings or {},
    }


class QueueViewModelTests(unittest.TestCase):
    def test_cost_formatting_never_coerces_unknown_to_zero(self):
        self.assertEqual(qvm.format_cost_value(None), "未知")
        self.assertEqual(qvm.format_cost_value(True), "未知")
        self.assertEqual(qvm.format_cost_value(math.nan), "未知")
        self.assertEqual(qvm.format_cost_value(math.inf), "未知")
        self.assertEqual(qvm.format_cost_value("bad"), "未知")  # type: ignore[arg-type]
        self.assertEqual(qvm.format_cost_value(0.0), "$0.0000")
        self.assertEqual(qvm.format_cost_value(1.23456), "$1.2346")
        self.assertEqual(qvm.format_cost_value(2.5, currency="EUR"), "2.5000 EUR")

        self.assertEqual(qvm.format_cost_range(None, None), "未知")
        self.assertEqual(qvm.format_cost_range(None, 2.0), "$2.0000")
        self.assertEqual(qvm.format_cost_range(1.0, None), "$1.0000")
        self.assertEqual(qvm.format_cost_range(1.5, 1.5), "$1.5000")
        self.assertEqual(qvm.format_cost_range(2.0, 1.0), "$1.0000–$2.0000")

    def test_summarize_item_metrics_separates_all_six_buckets_and_costs(self):
        fresh = _make_item(
            "fresh",
            position=0,
            status="succeeded",
            current_stage="check",
            stages=[
                {
                    "stage_name": "prepare",
                    "status": "succeeded",
                    "result": {"artifact_reuse": {"reused_steps": ["a", "b"]}},
                },
                {
                    "stage_name": "translate",
                    "status": "succeeded",
                    "result": {
                        "action": "started_new_run",
                        "model_calls_dispatched": True,
                        "progress": {
                            "items": {"accepted": 10, "expected": 12, "unresolved": 2},
                            "usage": {
                                "actual_cost": None,
                                "estimated_cost": 0.45,
                                "currency": "USD",
                                "total_tokens": 5000,
                                "billing_unknown_attempts": 1,
                            },
                        },
                        "valid_translations": {
                            "accepted_items": 10,
                            "expected_items": 12,
                            "unresolved_items": 2,
                            "outcome_unknown_items": 1,
                            "valid_count": 9,
                            "failed_count": 1,
                        },
                    },
                },
                {
                    "stage_name": "check",
                    "status": "succeeded",
                    "result": {
                        "check_conclusion": {
                            "check_status": "ok",
                            "writeback_gate": {"decision": "allow"},
                            "structural_blocker_count": 0,
                        },
                        "quality_warnings": {"quality_findings_count": 3, "warning_count": 3, "blocker_count": 0},
                    },
                },
            ],
            valid_translations={
                "accepted_items": 10,
                "expected_items": 12,
                "unresolved_items": 2,
                "outcome_unknown_items": 1,
                "valid_count": 9,
                "failed_count": 1,
            },
            check_conclusion={
                "check_status": "ok",
                "writeback_gate": {"decision": "allow"},
                "structural_blocker_count": 0,
            },
            quality_warnings={"quality_findings_count": 3, "warning_count": 3, "blocker_count": 0},
        )
        adopted = _make_item(
            "adopted",
            position=1,
            status="succeeded",
            current_stage="check",
            stages=[
                {
                    "stage_name": "translate",
                    "status": "succeeded",
                    "result": {
                        "action": "adopted_existing_completed",
                        "model_calls_dispatched": False,
                        "progress": {
                            "items": {"accepted": 7, "expected": 7, "unresolved": 0},
                            "usage": {"actual_cost": 0.12, "estimated_cost": None, "currency": "USD"},
                        },
                        "valid_translations": {
                            "accepted_items": 7,
                            "expected_items": 7,
                            "unresolved_items": 0,
                            "outcome_unknown_items": 0,
                            "valid_count": 7,
                            "failed_count": 0,
                        },
                    },
                }
            ],
        )

        m_fresh = qvm.summarize_item_metrics(fresh)
        self.assertEqual(m_fresh["this_round_processed"], 10)
        self.assertEqual(m_fresh["history_reused"], 0)
        self.assertEqual(m_fresh["prepare_reused_steps"], 2)
        self.assertEqual(m_fresh["valid_results"], 9)
        self.assertEqual(m_fresh["failed_count"], 1)
        self.assertEqual(m_fresh["unfinished_count"], 3)
        self.assertEqual(m_fresh["check_conclusion"]["writeback_gate_decision"], "allow")
        self.assertFalse(m_fresh["check_conclusion"]["writeback_executed"])
        self.assertIsNone(m_fresh["actual_cost_usd"])
        self.assertEqual(m_fresh["actual_cost_display"], "未知")
        self.assertAlmostEqual(m_fresh["estimated_cost_min_usd"], 0.45)
        self.assertEqual(m_fresh["estimated_cost_display"], "$0.4500")
        self.assertFalse(m_fresh["has_writeback_action"])

        m_adopted = qvm.summarize_item_metrics(adopted)
        self.assertEqual(m_adopted["this_round_processed"], 0)
        self.assertEqual(m_adopted["history_reused"], 7)
        self.assertEqual(m_adopted["valid_results"], 7)
        self.assertEqual(m_adopted["failed_count"], 0)
        self.assertEqual(m_adopted["unfinished_count"], 0)
        self.assertAlmostEqual(m_adopted["actual_cost_usd"], 0.12)
        self.assertEqual(m_adopted["actual_cost_display"], "$0.1200")
        self.assertIsNone(m_adopted["estimated_cost_min_usd"])
        self.assertEqual(m_adopted["estimated_cost_display"], "未知")

        overview = qvm.summarize_job_overview(
            {
                "job_id": "job-1",
                "mode": "prepare_and_translate",
                "status": "completed",
                "options": {"model_override": "gemini-fast", "budget_usd": 5.0},
                "counts": {"total": 2, "succeeded": 2},
                "items": [fresh, adopted],
            }
        )
        self.assertFalse(overview["has_writeback_action"])
        self.assertEqual(overview["model_override"], "gemini-fast")
        self.assertEqual(overview["budget_usd"], 5.0)
        totals = overview["totals"]
        self.assertEqual(totals["this_round_processed"], 10)
        self.assertEqual(totals["history_reused"], 7)
        self.assertEqual(totals["valid_results"], 16)
        self.assertEqual(totals["failed_count"], 1)
        self.assertEqual(totals["unfinished_count"], 3)
        self.assertAlmostEqual(totals["actual_cost_usd"], 0.12)
        self.assertTrue(totals["actual_cost_incomplete"])
        self.assertIn("部分未知", totals["actual_cost_display"])
        self.assertAlmostEqual(totals["estimated_cost_min_usd"], 0.45)
        self.assertTrue(totals["estimated_cost_incomplete"])
        self.assertEqual(overview["check_summary"]["gate_allow_count"], 1)
        self.assertEqual(overview["check_summary"]["unchecked_count"], 1)

    def test_allowed_actions_across_all_job_statuses(self):
        cases = {
            "pending": {"start": True, "pause": True, "resume": False, "stop": True, "retry_failed": False},
            "running": {"start": False, "pause": True, "resume": False, "stop": True, "retry_failed": False},
            "pause_requested": {"start": False, "pause": False, "resume": True, "stop": True, "retry_failed": False},
            "paused": {"start": False, "pause": False, "resume": True, "stop": True, "retry_failed": False},
            "stop_requested": {"start": False, "pause": False, "resume": False, "stop": False, "retry_failed": False},
            "stopped": {"start": False, "pause": False, "resume": False, "stop": False, "retry_failed": False},
            "completed": {"start": False, "pause": False, "resume": False, "stop": False, "retry_failed": False},
            "completed_with_errors": {"start": False, "pause": False, "resume": False, "stop": False, "retry_failed": True},
            "failed": {"start": False, "pause": False, "resume": False, "stop": False, "retry_failed": True},
        }
        for status, expected in cases.items():
            items = [_make_item("i1", status="failed" if status in {"completed_with_errors", "failed"} else "pending")]
            actions = qvm.allowed_job_actions({"status": status, "items": items})
            self.assertEqual(actions, expected, f"mismatch for status={status}")

    def test_allowed_item_actions_reorder_skip_retry(self):
        snap = {
            "status": "pending",
            "items": [
                _make_item("p0", position=0, status="succeeded"),
                _make_item("p1", position=1, status="pending"),
                _make_item("p2", position=2, status="pending"),
                _make_item("f3", position=3, status="failed"),
            ],
        }
        self.assertEqual(
            qvm.allowed_item_actions(snap, snap["items"][0]),
            {"move_up": False, "move_down": False, "skip": False, "retry": False},
        )
        self.assertEqual(
            qvm.allowed_item_actions(snap, snap["items"][1]),
            {"move_up": False, "move_down": True, "skip": True, "retry": False},
        )
        self.assertEqual(
            qvm.allowed_item_actions(snap, snap["items"][2]),
            {"move_up": True, "move_down": False, "skip": True, "retry": False},
        )
        self.assertEqual(
            qvm.allowed_item_actions(snap, snap["items"][3]),
            {"move_up": False, "move_down": False, "skip": True, "retry": True},
        )
        stopped_snap = {"status": "stopped", "items": snap["items"]}
        self.assertFalse(qvm.allowed_item_actions(stopped_snap, snap["items"][3])["retry"])
        self.assertFalse(qvm.allowed_item_actions(stopped_snap, snap["items"][1])["move_down"])


if __name__ == "__main__":
    unittest.main()
