"""Original SugarCube fixtures through the durable Sync model callback."""

from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest import mock

from engine_adapters import InventoryPolicy, ProjectDiscoveryRequest, SugarCubeAdapter
from engine_adapters.sugarcube_requests import SugarCubeRequestBudget
from execution.durable_sync_executor import ProviderFailure
from execution.sugarcube_sync import (
    SugarCubeSync, _MacroSetting, _fit_project_context, _input_estimate, _request_prompt,
    glossary_preflight, macro_setting_preflight,
)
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
    def plan(sync, *, context=12_000, output=2_000, **settings):
        return sync.build_plan(context_window_tokens=context, max_output_tokens=output, **settings)

    @staticmethod
    def target_rows(request):
        payload = json.loads(request["user_prompt"])
        return payload["targets"]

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

    def test_model_payload_contains_only_explicit_target_ids(self):
        from execution.sugarcube_batch_offline import make_row

        sync = self.fixture("scene_hub.html")
        for grouping in ("scene", "file_order"):
            with self.subTest(grouping=grouping):
                build = self.plan(sync, request_grouping=grouping, scene_budget=SugarCubeRequestBudget(max_items=3))
                context_rows, linked_rows = [], []
                for request in build.requests:
                    wire = json.loads(make_row(request).encoded)
                    prompt = json.loads(wire["request"]["contents"][0]["parts"][0]["text"])
                    self.assertNotIn("texts", prompt)
                    self.assertEqual([row["occurrence_id"] for row in prompt["targets"]], request.expected_ids)
                    self.assertEqual(prompt["expected_ids"], request.expected_ids)
                    context_rows.extend(prompt["context"])
                    for reference in prompt["references"]:
                        self.assertNotIn("trigger_id", reference)
                        linked_rows.extend(reference["texts"])
                for row in [*context_rows, *linked_rows]:
                    self.assertNotIn("occurrence_id", row)
                    self.assertNotIn("id", row)
                self.assertTrue(any(row["text"] for row in context_rows))
                self.assertTrue(any(row["text"] for row in linked_rows))

    def test_batch_rejects_echoed_read_only_id_and_duplicate_targets(self):
        from execution.sugarcube_batch_remote import validate_part_results

        sync = self.fixture("scene_hub.html")
        for request in self.plan(sync).requests:
            prompt = json.loads(request.user_prompt)
            if prompt["context"]:
                break
        else:
            self.fail("Expected ordinary context in the fixture")
        read_only = prompt["context"][0]
        old_id = next(item for item, row in sync.occurrences.items() if row.unit.text == read_only["text"])
        self.assertNotIn(old_id, request.expected_ids)
        self.assertNotIn(old_id, request.user_prompt)

        expected = request.expected_ids
        good = [{"id": item, "translation": "译 " + sync.occurrences[item].unit.text} for item in expected]
        part = {"requests": [{"key": request.request_id, "expected_ids": expected}]}

        def parse(translations):
            row = {"key": request.request_id, "response": {"text": json.dumps({"translations": translations})}}
            return validate_part_results(json.dumps(row).encode(), part, sync)[:2]

        accepted, unresolved = parse(list(reversed(good)))
        self.assertEqual(set(accepted), set(expected))
        self.assertFalse(unresolved)
        for extra in ({"id": old_id, "translation": "参考回显"}, good[0], {**good[0], "translation": "重复冲突"}):
            with self.subTest(extra=extra):
                accepted, unresolved = parse([*good, extra])
                self.assertFalse(accepted)
                self.assertEqual(unresolved, [{
                    "key": request.request_id, "expected_ids": expected, "reason": "unexpected_or_duplicate_target_id",
                }])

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

    def test_glossary_matches_only_targets_and_is_stable_when_truncated(self):
        sync = self.fixture("short_event.html")
        base = self.plan(sync)
        self.assertEqual(base, self.plan(sync, glossary={"normalize_map": {"Unknown term": "测试"}}))
        terms = {"ferry": "渡船", "pilot": "领航员", "ramp": "坡道" * 300}
        built = self.plan(sync, glossary={"normalize_map": terms, "preserve_terms": ["Jun"]})
        reverse = self.plan(sync, glossary={"normalize_map": dict(reversed(list(terms.items())))})
        self.assertEqual(built, reverse)
        stats = glossary_preflight(built.plan, 512)
        self.assertEqual(stats["matched"], 3)
        self.assertEqual(stats["included"], 2)
        self.assertEqual(stats["truncated_by_budget"], 1)
        self.assertEqual(stats["omitted_terms"], ["ramp"])
        for old, new in zip(base.requests, built.requests, strict=True):
            self.assertEqual(old.expected_ids, new.expected_ids)
            self.assertEqual(old.request_id, new.request_id)
        settlement = json.loads(built.requests[-1].user_prompt)
        self.assertNotIn("project_context", settlement)
        translation_plan.validate_plan_fingerprint(built.plan.to_dict())

    def test_glossary_reclaims_farthest_cross_passage_row_and_keeps_protected_context(self):
        def row(item, pid, offset, text="ordinary prose", action=None, branches=()):
            return dict(occurrence_id=item, passage_id=pid, offset=offset, text=text, action=action,
                        trigger=None, branches=branches)

        branch = ({"group": 1, "arm": 0},)
        payload = {
            "expected_ids": ["target"],
            "texts": [
                row("far-cross", "left", 0, "distant text " * 25),
                row("near-cross", "left", 50),
                row("related", "here", 0, action=9),
                row("near", "here", 10),
                row("target", "here", 20, "Open the hatch.", action=9, branches=branch),
                row("same-branch", "here", 30, branches=branch),
            ],
            "references": [{"kind": "caller"}],
        }
        instruction = "Translate."
        limit = _input_estimate(instruction, _request_prompt(payload))
        glossary = {"normalize_map": {"hatch": "舱门", "ordinary": "普通"}}
        fitted, diagnostics = _fit_project_context(
            payload, instruction, limit, glossary, 512, _MacroSetting("", 512),
        )
        detail = diagnostics["glossary"]
        self.assertEqual(fitted["expected_ids"], ["target"])
        self.assertEqual(fitted["references"], payload["references"])
        self.assertEqual(fitted["texts"], payload["texts"][1:])
        self.assertEqual(fitted["project_context"]["glossary"], [
            {"source": "hatch", "target": "舱门", "kind": "normalize"},
        ])
        self.assertEqual(detail["cross_passage_rows_evicted"], 1)
        self.assertEqual(detail["matched"], 1)
        self.assertLessEqual(_input_estimate(instruction, _request_prompt(fitted)), limit)
        macro = _MacroSetting("Keep narration plain. " * 19, 512)
        stacked, diagnostics = _fit_project_context(payload, instruction, limit, glossary, 512, macro)
        self.assertEqual(stacked["texts"], payload["texts"][2:])
        self.assertEqual(stacked["references"], payload["references"])
        self.assertEqual(stacked["project_context"]["setting"], [macro.text])
        self.assertEqual(diagnostics["glossary"]["cross_passage_rows_evicted"], 1)
        self.assertEqual(diagnostics["macro_setting"]["cross_passage_rows_evicted"], 1)
        self.assertLessEqual(_input_estimate(instruction, _request_prompt(stacked)), limit)

        protected = {**payload, "texts": payload["texts"][2:]}
        tight_limit = _input_estimate(instruction, _request_prompt(protected))
        unchanged, diagnostics = _fit_project_context(protected, instruction, tight_limit, {}, 512, macro)
        self.assertEqual(unchanged, protected)
        self.assertEqual(diagnostics["macro_setting"]["over_input_requests"], 1)

    def test_oversized_macro_setting_is_omitted_whole_without_displacing_rows(self):
        sync = self.fixture("short_event.html")
        base = self.plan(sync)
        self.assertEqual(self.plan(sync, macro_setting=""), base)
        oversized = self.plan(sync, macro_setting="Preserve this complete paragraph. " * 30)
        self.assertEqual(oversized.requests, base.requests)
        stats = macro_setting_preflight(oversized.plan, 512, "ready")
        self.assertEqual(stats["status"], "over_budget")
        self.assertGreater(stats["required_units_per_request"], 512)
        self.assertEqual(stats["over_budget_requests"], len(base.requests))
        self.assertEqual(stats["estimated_units"], 0)
        self.assertEqual(stats["cross_passage_rows_evicted"], 0)

    def test_offline_batch_queue_limit_splits_without_reordering_or_rebuilding_requests(self):
        from execution.sugarcube_batch_offline import _Row, _split

        rows = [_Row(str(i), [str(i)], b"frozen\n", tokens, 4096)
                for i, tokens in enumerate((6, 4, 5, 5, 1))]
        self.assertEqual(list(_split(rows, 9, 10)), [rows[:2], rows[2:4], rows[4:]])
        self.assertEqual(list(_split(rows, 2, 100)), [rows[:2], rows[2:4], rows[4:]])
        with self.assertRaisesRegex(ValueError, "single-package limit"):
            list(_split(rows, 9, 5))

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
        child_prompt = json.loads(child["user_prompt"])
        self.assertEqual([row["occurrence_id"] for row in child_prompt["targets"]], [failed])
        self.assertEqual(child_prompt["references"], settlement_payload["references"])
        demoted = [
            {key: value for key, value in row.items() if key != "occurrence_id"}
            for row in settlement_payload["targets"] if row["occurrence_id"] != failed
        ]
        self.assertCountEqual(child_prompt["context"], settlement_payload["context"] + demoted)
        self.assertTrue(all("occurrence_id" not in row for row in child_prompt["context"]))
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
        # Both the store's retry check and the executor's shared gate use this UTC clock.
        deadline = datetime.fromisoformat(store.rate_limit_deadlines()[0])
        with (
            mock.patch("execution.sync_run_contracts.datetime", wraps=datetime) as clock,
            mock.patch("execution.sugarcube_sync.build_sugarcube_request_preview") as replan,
        ):
            clock.now.return_value = deadline - timedelta(seconds=1)
            waiting = service.resume(run_id, wait_for_backoff=False)
            self.assertEqual(waiting["run_status"], RunStatus.RUNNING.value)
            resumed_model.assert_not_called()
            clock.now.return_value = deadline + timedelta(minutes=5)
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
