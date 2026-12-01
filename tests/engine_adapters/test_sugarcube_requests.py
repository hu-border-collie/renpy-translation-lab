from html import unescape
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from engine_adapters import (
    InventoryPolicy,
    ProjectDiscoveryRequest,
    SugarCubeAdapter,
    ValidatedTranslation,
)
from engine_adapters.coverage import stable_json_dumps
from engine_adapters.sugarcube_requests import (
    SugarCubeRequestBudget,
    build_sugarcube_request_preview,
    retry_sugarcube_request,
)


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "sugarcube_2373"


class SugarCubeRequestTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "fixture.html"
        self.adapter = SugarCubeAdapter()

    def inputs(self, name, edit=lambda html: html):
        self.original = edit((FIXTURES / name).read_text(encoding="utf-8"))
        self.path.write_bytes(self.original.encode("utf-8"))
        self.project = self.adapter.discover_project(
            ProjectDiscoveryRequest(str(self.path), "", "schinese")
        )
        self.inventory = self.adapter.inventory_candidates(self.project, InventoryPolicy())
        self.ids = [
            candidate.candidate_id for candidate in self.inventory.candidates if candidate.unit
        ]

    def build(self, *, ids=None, **options):
        return build_sugarcube_request_preview(
            self.adapter,
            self.project,
            self.inventory,
            self.ids if ids is None else ids,
            **options,
        )

    @staticmethod
    def targets(request):
        return [row for row in request.texts if row.occurrence_id in request.expected_ids]

    def assert_target_partition(self, plan):
        actual = [item for request in plan.requests for item in request.expected_ids] + list(
            plan.deferred
        )
        self.assertCountEqual(actual, self.ids)

    def test_short_event_requests_keep_trigger_outcomes_and_unique_settlement(self):
        self.inputs("short_event.html")
        plan = self.build()
        self.assert_target_partition(plan)
        event, settlement = plan.requests
        rows = {row.text: row for row in self.targets(event)}
        self.assertEqual(
            set(rows),
            {
                "The ferry is ready to leave.",
                "Secure the ramp",
                "You secure the ramp.",
                "The pilot thanks you.",
                "Nobody notices.",
                "Ignore the ramp",
                "The ramp comes loose.",
            },
        )
        for label, outcome in (
            ("Secure the ramp", "You secure the ramp."),
            ("Ignore the ramp", "The ramp comes loose."),
        ):
            self.assertEqual(rows[label].action, rows[outcome].action)
            self.assertEqual(rows[outcome].selector, "#board")
        self.assertNotEqual(rows["Secure the ramp"].action, rows["Ignore the ramp"].action)
        positive = rows["The pilot thanks you."].branches[-1]
        negative = rows["Nobody notices."].branches[-1]
        self.assertEqual(positive.group, negative.group)
        self.assertEqual(negative.earlier_conditions, ("$helper",))
        refs = [ref for ref in event.references if ref.kind == "include"]
        self.assertEqual(
            [ref.trigger_id for ref in refs],
            [
                rows["Secure the ramp"].occurrence_id,
                rows["Ignore the ramp"].occurrence_id,
            ],
        )
        callers = [ref for ref in settlement.references if ref.kind == "caller"]
        self.assertEqual(
            [ref.assignments for ref in callers], [(("$points", "2"),), (("$points", "-1"),)]
        )
        self.assertTrue(all(ref.selector == "#board" for ref in callers))
        self.assertTrue(
            all(
                row["role"] == "context"
                for ref in settlement.to_dict()["references"]
                for row in ref["texts"]
            )
        )
        result_text = self.targets(settlement)[0]
        self.assertEqual(result_text.placeholders, ("$points", "?name"))
        self.assertEqual(self.build(ids=self.ids[::-1]).to_dict(), plan.to_dict())

    def test_file_order_groups_passages_and_retains_read_only_relationships(self):
        self.inputs("short_event.html", lambda html: html.replace('startnode="1"', 'startnode="20"')
                    .replace('pid="1"', 'pid="20"').replace('pid="2"', 'pid="10"'))
        plan = self.build(ids=self.ids[::-1], grouping="file_order")
        request, = plan.requests
        self.assertIsNone(request.passage_id)
        self.assertEqual(request.expected_ids, tuple(self.ids))
        self.assertEqual(list(dict.fromkeys(row.passage_id for row in self.targets(request))),
                         ["20", "10"])
        self.assertEqual([ref.assignments for ref in request.references if ref.kind == "caller"],
                         [(("$points", "2"),), (("$points", "-1"),)])
        self.assertEqual(len([ref for ref in request.references if ref.kind == "include"]), 2)
        self.assertTrue(all(row["role"] == "context"
                            for ref in request.to_dict()["references"] for row in ref["texts"]))

        split = self.build(grouping="file_order", budget=SugarCubeRequestBudget(max_items=4))
        self.assertGreater(len(split.requests), 1)
        self.assertEqual([item for chunk in split.requests for item in chunk.expected_ids], self.ids)

    def test_request_inference_is_independent_of_names_and_action_count(self):
        def edit(html):
            return (
                html.replace("Canal Crossing", "Station Deck")
                .replace("Trip Record", "Summary")
                .replace(
                    "$points",
                    "$rating",
                )
                .replace(
                    "</tw-passagedata>",
                    """&lt;&lt;link "Inspect the rope"&gt;&gt;&lt;&lt;set $rating to 4&gt;&gt;
&lt;&lt;replace "#board"&gt;&gt;The rope is ready.&lt;&lt;include "Summary"&gt;&gt;
&lt;&lt;/replace&gt;&gt;&lt;&lt;/link&gt;&gt;</tw-passagedata>""",
                    1,
                )
            )

        self.inputs("short_event.html", edit)
        plan = self.build()
        self.assert_target_partition(plan)
        event, settlement = plan.requests
        by_text = {row.text: row for row in self.targets(event)}
        third = by_text["Inspect the rope"]
        self.assertEqual(third.action, by_text["The rope is ready."].action)
        self.assertEqual(
            [ref.assignments for ref in settlement.references],
            [(("$rating", "2"),), (("$rating", "-1"),), (("$rating", "4"),)],
        )

    def test_hub_splits_distinct_scenes_even_when_all_text_fits(self):
        self.inputs("scene_hub.html")
        plan = self.build()
        self.assert_target_partition(plan)
        hub = [request for request in plan.requests if request.passage_id == "20"]
        self.assertEqual(
            [tuple(row.text for row in self.targets(request)) for request in hub],
            [
                ("Welcome to the station.",),
                ("The caretaker offers a map.", "Read the station notice"),
                (
                    "Jun checks the antenna.",
                    "Jun waves again.",
                    "Jun introduces herself.",
                    "Follow Jun",
                ),
                ("Lee checks the workshop.", "Follow Lee"),
            ],
        )
        self.assertTrue(
            all(not any("Lee" in row.text for row in request.texts) for request in hub[1:3])
        )
        self.assertFalse(any("Jun" in row.text for row in hub[-1].texts))
        self.assertEqual(len(self.targets(hub[2])[1].branches), 2)
        self.assertEqual(
            self.targets(hub[-1])[0].branches[0].earlier_conditions, ("$firstVisit", "$draw is 1")
        )
        self.assertTrue(
            all(sum(ref.passage_id == "24" for ref in request.references) == 1 for request in hub)
        )
        self.assertEqual(sum(request.passage_id == "24" for request in plan.requests), 1)
        self.assertEqual(
            [ref.passage_id for ref in hub[2].references if ref.kind == "destination"],
            ["22"],
        )

    def test_split_and_retry_keep_action_context_and_exact_target_ids(self):
        self.inputs("short_event.html")
        plan = self.build(budget=SugarCubeRequestBudget(max_items=2, max_context_chars=2000))
        self.assert_target_partition(plan)
        self.assertTrue(all(len(req.expected_ids) <= 2 for req in plan.requests))
        request = next(
            req
            for req in plan.requests
            if any(row.text == "Nobody notices." for row in self.targets(req))
        )
        affected = next(row for row in request.texts if row.text == "Nobody notices.")
        trigger = next(row for row in request.texts if row.text == "Secure the ramp")
        self.assertEqual(trigger.action, affected.action)
        self.assertNotIn(trigger.occurrence_id, request.expected_ids)
        self.assertTrue(any(ref.trigger_id == trigger.occurrence_id for ref in request.references))
        retry = retry_sugarcube_request(request, [affected.occurrence_id])
        self.assertEqual(retry.expected_ids, (affected.occurrence_id,))
        self.assertEqual(retry.texts, request.texts)
        self.assertEqual(retry.references, request.references)
        self.assertEqual(retry.retry_of, request.request_id)
        self.assertNotEqual(retry.request_id, request.request_id)
        frozen = json.loads(json.dumps(retry.to_dict()))
        self.assertEqual(
            [row["occurrence_id"] for row in frozen["texts"] if row["role"] == "target"],
            [affected.occurrence_id],
        )
        with self.assertRaisesRegex(ValueError, "invalid_retry_scope"):
            retry_sugarcube_request(request, [trigger.occurrence_id])

    def test_caps_and_reference_diagnostics(self):
        self.inputs(
            "scene_hub.html",
            lambda html: html.replace(
                "[[Return to the landing|Landing]]",
                "[[Return to the landing|Landing]]"
                '&lt;&lt;include "Landing"&gt;&gt;&lt;&lt;include $chosen&gt;&gt;',
            ),
        )
        plan = self.build(budget=SugarCubeRequestBudget(max_target_chars=24, max_context_chars=250))
        self.assert_target_partition(plan)
        self.assertTrue(plan.deferred)
        self.assertEqual(
            {reason for reason, _, _ in plan.diagnostics}, {"include_cycle", "dynamic_include"}
        )
        self.assertTrue(any(req.context_omitted for req in plan.requests))
        for req in plan.requests:
            payload = req.to_dict()
            entries = [row for row in payload["texts"] if row["role"] == "context"]
            used = sum(
                len(stable_json_dumps(row)) + 1 for row in (*entries, *payload["references"])
            )
            self.assertLessEqual(used, 250)

    def test_nested_trigger_does_not_change_parent_assignment_context(self):
        self.inputs(
            "short_event.html",
            lambda html: html.replace(
                "You secure the ramp.",
                """You secure the ramp.
&lt;&lt;link "Recheck the ramp"&gt;&gt;&lt;&lt;set $points to 9&gt;&gt;
&lt;&lt;replace "#board"&gt;&gt;The ramp is steady.&lt;&lt;include "Trip Record"&gt;&gt;
&lt;&lt;/replace&gt;&gt;&lt;&lt;/link&gt;&gt;""",
            ),
        )
        event, settlement = self.build().requests
        rows = {row.text: row for row in self.targets(event)}
        self.assertEqual(rows["Secure the ramp"].action, rows["Recheck the ramp"].action)
        self.assertNotEqual(rows["Secure the ramp"].trigger, rows["Recheck the ramp"].trigger)
        assignments = {ref.texts[0].text: ref.assignments for ref in settlement.references}
        self.assertEqual(assignments["Secure the ramp"], (("$points", "2"),))
        self.assertEqual(assignments["Recheck the ramp"], (("$points", "9"),))

    def test_placeholder_round_trip_and_unresolved_replace(self):
        self.inputs("short_event.html")
        occurrences = self.adapter.extract_occurrences(self.project, self.inventory, self.ids)
        result = next(row for row in occurrences if "$points points" in row.unit.text)
        for invalid in (
            "本次得到 ?name。",
            "本次得到 $pointsExtra 点，?name。",
            "你好 ?name，获得 $points 点。",
        ):
            self.assertEqual(self.adapter.validate_translation(result, invalid).status, "block")
        translated = "本次得到 $points 点，?name。"
        validated = ValidatedTranslation(
            result, translated, self.adapter.validate_translation(result, translated)
        )
        outcome = next(row for row in occurrences if row.unit.text == "The ramp comes loose.")
        replaced = ValidatedTranslation(
            outcome,
            "坡道松脱了。",
            self.adapter.validate_translation(outcome, "坡道松脱了。"),
        )
        live = self.adapter.read_live_documents(self.project)
        preview = unescape(
            self.adapter.render_html(self.project, [validated, replaced], live).decode()
        )
        self.assertIn(translated, preview)
        self.assertIn('<<replace "#board">>\n坡道松脱了。\n<<include "Trip Record">>', preview)
        self.assertEqual(self.path.read_bytes(), self.original.encode())
        self.inputs("short_event.html", lambda html: html.replace('id="board"', 'id="unexpected"'))
        plan = self.build()
        self.assertEqual([req.passage_id for req in plan.requests], ["2"])
        self.assertIn(("sugarcube.markup.replace_target_unresolved", "1", 0), plan.diagnostics)

    def test_adjacent_template_and_variable_are_both_required(self):
        self.inputs(
            "short_event.html",
            lambda html: html.replace("You earned $points points, ?name.", "Score: $points?name."),
        )
        plan = self.build()
        row = next(
            row for req in plan.requests for row in self.targets(req) if "Score:" in row.text
        )
        self.assertEqual(row.placeholders, ("$points", "?name"))
        (occurrence,) = self.adapter.extract_occurrences(
            self.project, self.inventory, [row.occurrence_id]
        )
        for invalid in ("得分：$points。", "得分：?name。", "得分：$points?other。"):
            with self.subTest(translation=invalid):
                self.assertEqual(
                    self.adapter.validate_translation(occurrence, invalid).status, "block"
                )
        translated = "得分：$points?name点。"
        validated = ValidatedTranslation(
            occurrence, translated, self.adapter.validate_translation(occurrence, translated)
        )
        preview = self.adapter.render_html(
            self.project, [validated], self.adapter.read_live_documents(self.project)
        )
        self.assertIn(translated, unescape(preview.decode("utf-8")))
        self.assertEqual(self.path.read_bytes(), self.original.encode("utf-8"))

    def test_story_variable_can_touch_chinese_prose(self):
        self.inputs("short_event.html")
        row = next(
            row for request in self.build().requests for row in self.targets(request)
            if "You earned $points points" in row.text
        )
        (occurrence,) = self.adapter.extract_occurrences(
            self.project, self.inventory, [row.occurrence_id]
        )
        self.assertEqual(row.placeholders, ("$points", "?name"))
        translated = "这次得到$points点，?name。"
        validation = self.adapter.validate_translation(occurrence, translated)
        self.assertEqual(validation.status, "pass")
        preview = self.adapter.render_html(
            self.project,
            [ValidatedTranslation(occurrence, translated, validation)],
            self.adapter.read_live_documents(self.project),
        )
        self.assertIn(translated, unescape(preview.decode("utf-8")))
        for invalid in (
            "这次得到$pointsExtra点，?name。",
            "这次得到$points$extra点，?name。",
            "这次得到$points.total点，?name。",
            "这次得到$points[0]点，?name。",
            "这次得到$points点，?name。再加$extra分。",
        ):
            with self.subTest(translation=invalid):
                self.assertEqual(
                    self.adapter.validate_translation(occurrence, invalid).status, "block"
                )

    def test_unprotected_template_forms_are_reported_as_dynamic(self):
        for name in ("name", "player-name"):
            with self.subTest(name=name):
                self.inputs(
                    "short_event.html",
                    lambda html: html.replace(
                        "You earned $points points, ?name.", f"Score: $points?{name}.display."
                    ),
                )
                matches = [c for c in self.inventory.candidates if "Score:" in c.raw_excerpt]
                self.assertEqual(len(matches), 1)
                self.assertEqual(matches[0].classification, "unsupported")
                self.assertIn("sugarcube.dynamic_text", matches[0].reason_codes)

    def test_hyphenated_templates_preserve_the_full_runtime_name(self):
        for source, translated, shortened, expected in (
            (
                "Welcome, ?player-name.",
                "欢迎，?player-name。",
                "欢迎，?player。",
                ("?player-name",),
            ),
            (
                "Score: $points?player_name-2-.",
                "得分：$points?player_name-2-分。",
                "得分：$points?player_name-2分。",
                ("$points", "?player_name-2-"),
            ),
        ):
            with self.subTest(source=source):
                self.inputs(
                    "short_event.html",
                    lambda html: html.replace("You earned $points points, ?name.", source),
                )
                plan = self.build()
                row = next(
                    row for req in plan.requests for row in self.targets(req) if row.text == source
                )
                (occurrence,) = self.adapter.extract_occurrences(
                    self.project, self.inventory, [row.occurrence_id]
                )
                self.assertEqual(
                    self.adapter.validate_translation(occurrence, shortened).status, "block"
                )
                self.assertEqual(row.placeholders, expected)
                validated = ValidatedTranslation(
                    occurrence,
                    translated,
                    self.adapter.validate_translation(occurrence, translated),
                )
                preview = self.adapter.render_html(
                    self.project, [validated], self.adapter.read_live_documents(self.project)
                )
                self.assertIn(translated, unescape(preview.decode("utf-8")))
