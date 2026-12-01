"""Original SugarCube fixtures through the durable Sync model callback."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest import mock

from engine_adapters import InventoryPolicy, ProjectDiscoveryRequest, SugarCubeAdapter
from execution.durable_sync_executor import ProviderFailure
from execution.sugarcube_sync import SugarCubeSync
from execution.sync_run_contracts import ErrorCategory, ErrorCode, RunStatus, SyncRunError
from execution.sync_run_store import SyncRunStore
from quality_review import translation_plan


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "sugarcube_2373"


class SugarCubeSyncTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "source.html"
        self.runs = self.root / "runs"

    def fixture(self, name):
        self.original = (FIXTURES / name).read_bytes()
        self.source.write_bytes(self.original)
        return self.discover()

    def discover(self, *, reverse=False):
        adapter = SugarCubeAdapter()
        project = adapter.discover_project(ProjectDiscoveryRequest(str(self.source), "", "schinese"))
        inventory = adapter.inventory_candidates(project, InventoryPolicy())
        ids = [candidate.candidate_id for candidate in inventory.candidates if candidate.unit]
        return SugarCubeSync(adapter, project, inventory, ids[::-1] if reverse else ids)

    @staticmethod
    def plan(sync, *, context=12_000, output=2_000):
        return sync.build_plan(context_window_tokens=context, max_output_tokens=output)

    @staticmethod
    def target_rows(request):
        payload = json.loads(request["user_prompt"])
        return [
            row for row in payload["texts"] if row["occurrence_id"] in request["expected_ids"]
        ]

    def response(self, request, replace_translations=None):
        overrides = replace_translations or {}
        return {
            "parsed": {
                "translations": [
                    {"id": row["occurrence_id"], "translation": overrides.get(
                        row["occurrence_id"], "译 " + row["text"],
                    )}
                    for row in self.target_rows(request)
                ],
            },
        }

    def test_plan_keeps_hub_scenes_and_splits_only_as_budget_requires(self):
        sync = self.fixture("scene_hub.html")
        plan = self.plan(sync)
        translation_plan.validate_plan_fingerprint(plan.plan.to_dict())
        self.assertEqual(plan, self.plan(self.discover(reverse=True)))
        hub = [
            self.target_rows(request.to_dict()) for request in plan.requests
            if json.loads(request.user_prompt)["passage_id"] == "20"
        ]
        self.assertEqual([[row["text"] for row in group] for group in hub], [
            ["Welcome to the station."],
            ["The caretaker offers a map.", "Read the station notice"],
            ["Jun checks the antenna.", "Jun waves again.", "Jun introduces herself.", "Follow Jun"],
            ["Lee checks the workshop.", "Follow Lee"],
        ])
        self.assertEqual(
            hub[2][1]["branches"][-1]["group"], hub[2][2]["branches"][-1]["group"],
        )

        split = self.plan(sync, output=280)
        trimmed = self.plan(sync, context=4_000)
        self.assertGreater(len(split.requests), len(plan.requests))
        self.assertTrue(any(
            chunk.context_window_spec["token_context_omitted"] for chunk in trimmed.plan.chunks
        ))
        for build, context, output in ((split, 12_000, 280), (trimmed, 4_000, 2_000)):
            self.assertCountEqual(
                [item for request in build.requests for item in request.expected_ids],
                list(sync.occurrences),
            )
            for chunk, request in zip(build.plan.chunks, build.requests, strict=True):
                spec = chunk.context_window_spec
                self.assertLessEqual(spec["input_token_estimate"] + output, context)
                self.assertLessEqual(spec["output_token_estimate"], output)
                self.assertEqual(request.generation_config["max_output_tokens"], output)
        with self.assertRaisesRegex(ValueError, "target_exceeds_token_budget"):
            self.plan(sync, output=50)
        with self.assertRaisesRegex(ValueError, "invalid_token_budget"):
            self.plan(sync, context=2_000, output=2_000)

    def test_input_budget_is_separate_from_the_reserved_output(self):
        sync = self.fixture("short_event.html")
        build = sync.build_plan(
            context_window_tokens=50_000, max_output_tokens=3_000, input_budget_tokens=2_000,
        )
        self.assertCountEqual(
            [item for request in build.requests for item in request.expected_ids], sync.occurrences,
        )
        for request in build.requests:
            self.assertLessEqual(request.capability_requirements["context_budget_tokens"], 2_000)
            self.assertEqual(request.generation_config["max_output_tokens"], 3_000)

    def test_partial_settlement_resumes_from_frozen_context_and_renders(self):
        sync = self.fixture("short_event.html")
        plan = self.plan(sync)
        event, settlement = plan.requests
        settlement_payload = json.loads(settlement.user_prompt)
        callers = [ref for ref in settlement_payload["references"] if ref["kind"] == "caller"]
        self.assertEqual([ref["assignments"] for ref in callers], [
            [["$points", "2"]], [["$points", "-1"]],
        ])
        failed = next(row["occurrence_id"] for row in self.target_rows(settlement.to_dict())
                      if "$points" in row["text"])
        first_calls = []

        def interrupted_model(request, _timeout):
            first_calls.append(request)
            if request["request_id"] == settlement.request_id:
                return self.response(request, {failed: "占位符丢失"})
            if request["request_id"] == event.request_id:
                return self.response(request)
            raise ProviderFailure(ErrorCategory.RATE_LIMIT, "mock.rate_limit", retry_after_seconds=60)

        snapshot = sync.service(self.runs, interrupted_model).start(
            plan, wait_for_backoff=False, policy={"max_in_flight": 1},
        )
        self.assertEqual(snapshot["run_status"], RunStatus.RUNNING.value)
        run_id = snapshot["run_id"]
        store = SyncRunStore(self.runs, run_id)
        self.assertEqual(
            store.get_plan(verify_hash=True)["plan"]["plan_fingerprint"], plan.plan.plan_fingerprint,
        )
        self.assertCountEqual(
            [row["item_id"] for row in store.list_item_results()],
            [item for item in sync.occurrences if item != failed],
        )
        self.assertEqual(len(first_calls), 3)
        child = first_calls[-1]
        self.assertEqual(child["expected_ids"], [failed])
        self.assertEqual(json.loads(child["user_prompt"]), {**settlement_payload, "expected_ids": [failed]})
        self.assertEqual(child["transport_metadata"]["retry_parent_request_id"], settlement.request_id)
        with self.assertRaisesRegex(ValueError, "run_incomplete"):
            sync.render_preview(store)

        resumed_model = mock.Mock(side_effect=lambda req, _: self.response(req))
        fresh_sync = self.discover()
        service = fresh_sync.service(self.runs, resumed_model)
        self.source.write_bytes(self.original + b"\n")
        with self.assertRaises(SyncRunError) as stale:
            service.resume(run_id, wait_for_backoff=False)
        self.assertIs(stale.exception.code, ErrorCode.SYNC_RUN_FRESHNESS_MISMATCH)
        resumed_model.assert_not_called()
        self.source.write_bytes(self.original)
        after_backoff = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
        with (
            mock.patch("execution.sync_run_store._now_iso", return_value=after_backoff),
            mock.patch("execution.sugarcube_sync.build_sugarcube_request_preview") as replan,
        ):
            finished = service.resume(run_id, wait_for_backoff=False)
            replan.assert_not_called()
        self.assertEqual(finished["run_status"], RunStatus.COMPLETED.value)
        resumed_model.assert_called_once()
        self.assertEqual(resumed_model.call_args.args[0], child)

        preview = fresh_sync.render_preview(store)
        html = preview.decode("utf-8")
        self.assertEqual(html.count("译 You earned $points points, ?name."), 1)
        self.assertIn("译 Secure the ramp", html)
        self.assertIn("译 The ramp comes loose.", html)
        self.assertEqual(self.source.read_bytes(), self.original)
        narrower = SugarCubeSync(
            fresh_sync.adapter, fresh_sync.project, fresh_sync.inventory, fresh_sync.approved_ids[:-1],
        )
        with self.assertRaisesRegex(ValueError, "approval_scope_changed"):
            narrower.render_preview(store)
        results = store.list_item_results()
        results[0]["translation_payload_json"] = json.dumps("篡改结果")
        with (
            mock.patch.object(store, "list_item_results", return_value=results),
            self.assertRaisesRegex(ValueError, "invalid_result"),
        ):
            fresh_sync.render_preview(store)
        self.source.write_bytes(self.original + b"\n")
        with self.assertRaisesRegex(ValueError, "stale_source"):
            fresh_sync.render_preview(store)
        with self.assertRaisesRegex(ValueError, "stale_source"):
            self.discover().render_preview(store)


if __name__ == "__main__":
    unittest.main()
