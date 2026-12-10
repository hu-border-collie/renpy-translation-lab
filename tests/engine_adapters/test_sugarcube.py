from codecs import BOM_UTF8
from dataclasses import replace
from html import escape, unescape
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from engine_adapters import (
    EngineAdapter,
    InventoryPolicy,
    ProjectDiscoveryRequest,
    SugarCubeAdapter,
    ValidatedTranslation,
    build_coverage_report,
    validate_coverage_report_freshness,
)
from engine_adapters.sugarcube_markup import placeholders, read_story, scan_passage
from engine_adapters.sugarcube_resources import relative_resource_kinds
from engine_adapters.writeback import render_writeback_plan


FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "sugarcube_2373" / "story.html"


class SugarCubeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "story.html"
        self.original = BOM_UTF8 + FIXTURE.read_bytes().replace(b"\r\n", b"\n").replace(
            b"\n", b"\r\n"
        )
        self.path.write_bytes(self.original)
        self.adapter = SugarCubeAdapter()
        self.project = self.discover()
        self.inventory = self.adapter.inventory_candidates(self.project, InventoryPolicy())
        self.live = self.adapter.read_live_documents(self.project)

    def discover(self):
        return self.adapter.discover_project(
            ProjectDiscoveryRequest(str(self.path), "", "schinese")
        )

    def occurrences(self, *texts):
        approved = [
            c.candidate_id
            for c in self.inventory.candidates
            if c.unit is not None and c.unit.text in texts
        ]
        return self.adapter.extract_occurrences(self.project, self.inventory, approved)

    def translated(self, occurrence, text):
        return ValidatedTranslation(
            occurrence, text, self.adapter.validate_translation(occurrence, text)
        )

    def coverage(self):
        draft = self.adapter.audit_extraction(self.project, self.inventory)
        digest = self.adapter.behavior_digest()
        report = build_coverage_report(
            self.project, self.inventory, draft, adapter_behavior_digest=digest
        )
        return report, digest

    def test_relocation_detects_static_resources_and_ignores_macro_text(self):
        html = FIXTURE.with_name("short_event.html").read_text(encoding="utf-8")
        head = (
            '<link rel="stylesheet" href="https://example.test/theme.css">'
            '<style>/* url(comment.png) */ a::after { content: "url(text.png)" }'
            'svg { mask: url(#icon) }</style>'
        )
        macro = '&lt;&lt;set $markup to \'&lt;img src="macro.png"&gt;\'&gt;&gt;'
        inlined = html.replace("</head>", head + "</head>", 1).replace(
            "</tw-passagedata>", macro + "</tw-passagedata>", 1
        )
        self.assertEqual(relative_resource_kinds(inlined), ())
        with_resources = inlined.replace(
            "</head>", '<style>@import "palette.css"; a { background: url(bg.png) }</style></head>', 1
        ).replace(
            "</tw-passagedata>",
            '&lt;img srcset="data:image/png;base64,AA 1x, card.png 2x"&gt;</tw-passagedata>',
            1,
        )
        self.assertEqual(relative_resource_kinds(with_resources), (
            "export <style>", "passage <img> srcset",
        ))

    def test_inventory_and_explicit_approval(self):
        self.assertIsInstance(self.adapter, EngineAdapter)
        self.assertEqual(self.inventory.files_scanned[0]["passage_count"], 5)
        found = {c.unit.text for c in self.inventory.candidates if c.unit is not None}
        self.assertTrue(
            {
                "Night Watch",
                "Salt & wind.",
                "The signal is lit.",
                "You know this route.",
                "The signal is dark.",
                "You see no signal.",
                "This path is new.",
                "Turn left",
                "Go indoors",
                "Continue",
                "Quiet Room",
                "Wait here",
                "The door closes.",
            }.issubset(found)
        )
        self.assertFalse(
            any("never translate" in t or "player.name" in t or "status" in t for t in found)
        )
        self.assertNotIn("The signal tower", found)
        self.assertIn("Hello there", found)
        self.assertTrue(
            any(
                c.evidence.get("detail") == "sugarcube.markup.html_asset"
                for c in self.inventory.candidates
            )
        )
        self.assertEqual(len(self.occurrences("Continue")), 2)
        occurrences = self.occurrences("Turn left")
        self.assertEqual([row.unit.text for row in occurrences], ["Turn left"])
        unsupported = next(
            c for c in self.inventory.candidates if c.classification == "unsupported"
        )
        with self.assertRaisesRegex(ValueError, "unavailable_candidate"):
            self.adapter.extract_occurrences(
                self.project, self.inventory, [unsupported.candidate_id]
            )
        report, digest = self.coverage()
        self.assertEqual(report.coverage_status, "attention")
        self.assertFalse(report.invariant_errors)
        self.assertEqual(
            validate_coverage_report_freshness(
                report, self.project, adapter_behavior_digest=digest
            ).effective_status,
            "attention",
        )

    def test_html_round_trip_preserves_targets_setters_and_original_bytes(self):
        replacement = {
            "Night Watch": "守夜",
            "Salt & wind.": "海盐 & 风",
            "Turn left": "往左转",
            "Go indoors": "进屋",
            "Quiet Room": "静室",
            "Wait here": "在这儿等",
        }
        results = [
            self.translated(o, replacement[o.unit.text]) for o in self.occurrences(*replacement)
        ]
        preview = self.adapter.render_html(self.project, results, self.live)
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertTrue(preview.startswith(BOM_UTF8))
        self.assertEqual(preview.count(b"\r\n"), self.original.count(b"\r\n"))
        after = read_story(preview.decode("utf-8-sig"))
        before = read_story(self.original.decode("utf-8-sig"))
        self.assertEqual(after.attributes, before.attributes)
        self.assertEqual(
            [p.attributes for p in after.passages], [p.attributes for p in before.passages]
        )
        self.assertEqual([p.raw for p in after.passages[1:]], [p.raw for p in before.passages[1:]])
        visible = unescape(after.passages[0].raw)
        for portion in (
            "<h1>守夜</h1>",
            "海盐 & 风",
            '[["往左转"->Quiet Room][$route = "left"]]',
            '[[Quiet Room<-"进屋"]]',
            '[["静室"|Quiet Room][$seen = true]]',
            '<<link "在这儿等" "Quiet Room">><<set $waited to true>><</link>>',
            "Hello, $player.name.",
            '<<if $signal is "on">>',
        ):
            self.assertIn(portion, visible)
        self.assertEqual(
            len(self.adapter.build_writeback_plan(self.project, results, self.live).operations), 6
        )

    def test_no_work_and_same_text_are_exact_noops(self):
        (occurrence,) = self.occurrences("Turn left")
        for results in ([], [self.translated(occurrence, "Turn left")]):
            self.assertEqual(
                self.adapter.render_html(self.project, results, self.live), self.original
            )

    def test_single_inline_pair_and_terminal_prefix_round_trip(self):
        source_rows = (
            b"  &#47;&#47; \tSnip &#38; clip. \t//  \r\n",
            b"The light is //  very  // bright &amp; steady, $name.\r\n",
            b"''Background''\r\n",
            b"==Upstairs==\r\n",
            b"  \\&gt; \tLook at the map.  \r\n",
        )
        expected_rows = tuple(row.encode("utf-8") for row in (
            "  &#47;&#47; \t修剪 &#38; 剪切。 \t//  \r\n",
            "灯光//  非常  //明亮 &amp; 稳定，$name。\r\n",
            "''背景''\r\n",
            "==楼上==\r\n",
            "  \\&gt; \t查看地图。  \r\n",
        ))
        marker = b"Salt &amp; wind.\r\n"
        source = self.original.replace(marker, marker + b"".join(source_rows))
        self.path.write_bytes(source)
        project = self.discover()
        inventory = self.adapter.inventory_candidates(project, InventoryPolicy())
        live = self.adapter.read_live_documents(project)
        edits = {
            "Snip {{sc:1:entity:&}} clip.": "修剪 {{sc:1:entity:&}} 剪切。",
            "The light is {{sc:1:open}}very{{sc:2:close}} bright {{sc:3:entity:&}} steady, $name.":
                "灯光{{sc:1:open}}非常{{sc:2:close}}明亮 {{sc:3:entity:&}} 稳定，$name。",
            "Background": "背景", "Upstairs": "楼上", "Look at the map.": "查看地图。",
        }
        ids = [row.candidate_id for row in inventory.candidates if row.unit and row.unit.text in edits]
        occurrences = self.adapter.extract_occurrences(project, inventory, ids)
        self.assertEqual([row.unit.text for row in occurrences], list(edits))
        (whole_sentence,) = [row for row in occurrences if row.unit.text.startswith("The light")]
        self.assertEqual(placeholders(whole_sentence.unit.text), (
            "{{sc:1:open}}", "{{sc:2:close}}", "{{sc:3:entity:&}}", "$name",
        ))
        frozen = [self.translated(row, row.unit.text) for row in occurrences]
        self.assertEqual(self.adapter.render_html(project, frozen, live), source)
        translated = [self.translated(row, edits[row.unit.text]) for row in occurrences]
        self.assertTrue(all(row.validation.status == "pass" for row in translated))
        actual = self.adapter.render_html(project, translated, live)
        self.assertEqual(actual, self.original.replace(marker, marker + b"".join(expected_rows)))
        self.assertEqual(self.path.read_bytes(), source)

        for corrupt in (
            "灯光非常亮。", "灯光{{sc:2:close}}亮{{sc:1:open}}{{sc:3:entity:&}}$name。",
            "灯光{{sc:1:open}}亮{{sc:2:close}}{{sc:2:close}}{{sc:3:entity:&}}$name。",
            "灯光{{sc:1:open}}{{sc:2:close}}亮{{sc:3:entity:&}}$name。",
            "灯光{{sc:1:open}}亮{{sc:2:close}}{{sc:3:entity:!}}$name。",
            "灯光{{sc:1:open}}//亮//{{sc:2:close}}{{sc:3:entity:&}}$name。",
        ):
            with self.subTest(corrupt=corrupt):
                self.assertEqual(self.translated(whole_sentence, corrupt).validation.status, "block")

    def test_multiple_inline_pairs_keep_formatting_and_entities_through_writeback(self):
        marker = b"Salt &amp; wind.\r\n"
        source_rows = (
            b'The baker&apos;s &quot;note&quot; stays &#47;&#47;  dry // and // safe  &#x2f;&#x2f;. '
            b'Keep &#47; and &#47;.\r\n'
            b'  \\&gt; \tRead __the label__ then &#39;&#39;the chart&#39;&#39; and ==the warning==: '
            b'&#36;na&#109;e &#38; ?ti&#116;le.  \r\n'
        )
        source = self.original.replace(marker, marker + source_rows)
        self.path.write_bytes(source)
        project = self.discover()
        inventory = self.adapter.inventory_candidates(project, InventoryPolicy())
        live = self.adapter.read_live_documents(project)
        selected = [row.candidate_id for row in inventory.candidates if row.unit and row.unit.text.startswith(
            ("The baker", "Read {{sc:"),
        )]
        self.assertEqual(len(selected), 2)
        repeated, mixed = self.adapter.extract_occurrences(project, inventory, selected)
        self.assertEqual(repeated.unit.text, (
            'The baker\'s "note" stays {{sc:1:open}}dry{{sc:2:close}} and {{sc:3:open}}safe{{sc:4:close}}. '
            'Keep {{sc:5:entity:/}} and {{sc:6:entity:/}}.'
        ))
        self.assertEqual(mixed.unit.text, (
            'Read {{sc:1:open}}the label{{sc:2:close}} then {{sc:3:open}}the chart{{sc:4:close}} and '
            '{{sc:5:open}}the warning{{sc:6:close}}: {{sc:7:reference:$name}} '
            '{{sc:8:entity:&}} {{sc:9:reference:?title}}.'
        ))
        unchanged = [self.translated(row, row.unit.text) for row in (repeated, mixed)]
        self.assertEqual(self.adapter.render_html(project, unchanged, live), source)

        normal = '“便条”要{{sc:1:open}}干燥{{sc:2:close}}并{{sc:3:open}}妥善保管{{sc:4:close}}。'
        ordinary_slashes = '保留 {{sc:5:entity:/}} 与 {{sc:6:entity:/}}。'
        mixed_translation = (
            '{{sc:1:open}}标签{{sc:2:close}}读过后，再看{{sc:3:open}}图表{{sc:4:close}}和'
            '{{sc:5:open}}提示{{sc:6:close}}：{{sc:7:reference:$name}} '
            '{{sc:8:entity:&}} {{sc:9:reference:?title}}。'
        )
        results = [self.translated(repeated, normal + ordinary_slashes), self.translated(mixed, mixed_translation)]
        self.assertTrue(all(result.validation.status == 'pass' for result in results))
        expected = (
            '“便条”要&#47;&#47;  干燥 //并// 妥善保管  &#x2f;&#x2f;。保留 &#47; 与 &#47;。\r\n'
            '  \\&gt; \t__标签__读过后，再看&#39;&#39;图表&#39;&#39;和==提示==：&#36;na&#109;e '
            '&#38; ?ti&#116;le。  \r\n'
        ).encode()
        self.assertEqual(self.adapter.render_html(project, results, live), source.replace(source_rows, expected))
        self.assertEqual(self.path.read_bytes(), source)

        for bad in (
            normal.replace('{{sc:3:open}}', '') + ordinary_slashes,
            normal.replace('{{sc:3:open}}', '{{sc:4:close}}') + ordinary_slashes,
            normal.replace('妥善保管', '') + ordinary_slashes,
            normal.replace('并', '') + ordinary_slashes,
            normal + '新增 //格式//。' + ordinary_slashes,
            normal + '/{{sc:5:entity:/}}新增/{{sc:6:entity:/}}。',
        ):
            with self.subTest(bad=bad):
                self.assertEqual(self.translated(repeated, bad).validation.status, 'block')

    def test_inline_format_can_cover_all_translated_prose(self):
        marker = b"Salt &amp; wind.\r\n"
        original_row = b"  It is &#47;&#47; \tcold &amp; windy\t //  \r\n"
        self.path.write_bytes(self.original.replace(marker, marker + original_row))
        project = self.discover()
        inventory = self.adapter.inventory_candidates(project, InventoryPolicy())
        original_text = "It is {{sc:1:open}}cold {{sc:2:entity:&}} windy{{sc:3:close}}"
        (candidate,) = [row for row in inventory.candidates if row.unit and row.unit.text == original_text]
        (occurrence,) = self.adapter.extract_occurrences(project, inventory, [candidate.candidate_id])
        translated = self.translated(occurrence, "{{sc:1:open}}寒冷 {{sc:2:entity:&}} 多风{{sc:3:close}}")
        self.assertEqual(translated.validation.status, "pass")

        preview = self.adapter.render_html(project, [translated], self.adapter.read_live_documents(project))
        expected = "  &#47;&#47; \t寒冷 &amp; 多风\t //  \r\n".encode("utf-8")
        self.assertEqual(preview, self.original.replace(marker, marker + expected))

    def test_quote_entities_are_editable_only_as_formatted_prose(self):
        marker = b"Salt &amp; wind.\r\n"
        source_rows = (
            "The baker&#39;s &quot;note&quot; is on the bench.",
            "The baker&apos;s &#34;note&#x22; is &#47;&#47;under the cup&#47;&#47; &#38; dry.",
            "&#39;&#39;The potter&#x27;s &quot;mark&quot;&#x27;&#x27;",
            "\\&gt; Read the keeper&apos;s &#34;note&#34;.",
            "Keep &#39;&#39;the baker&#39;s note&#39;&#39; dry.",
        )
        expected = {
            'The baker\'s "note" is on the bench.': "面包师的“便条”在工作台上。",
            'The baker\'s "note" is {{sc:1:open}}under the cup{{sc:2:close}} {{sc:3:entity:&}} dry.':
                "面包师的“便条”在{{sc:1:open}}杯子下面{{sc:2:close}} {{sc:3:entity:&}} 没有受潮。",
            'The potter\'s "mark"': "陶工的“印记”",
            'Read the keeper\'s "note".': "阅读看守人的“便条”。",
            "Keep {{sc:1:open}}the baker's note{{sc:2:close}} dry.":
                "保持{{sc:1:open}}面包师的'便条' {{sc:2:close}}干燥。",
        }
        source = self.original.replace(marker, marker + ("\r\n".join(source_rows) + "\r\n").encode())
        self.path.write_bytes(source)
        self.project = self.discover()
        self.inventory = self.adapter.inventory_candidates(self.project, InventoryPolicy())
        live = self.adapter.read_live_documents(self.project)
        occurrences = self.occurrences(*expected)
        self.assertEqual([row.unit.text for row in occurrences], list(expected))
        self.assertEqual(self.adapter.render_html(self.project, [
            self.translated(row, row.unit.text) for row in occurrences
        ], live), source)
        results = [self.translated(row, expected[row.unit.text]) for row in occurrences]
        self.assertTrue(all(result.validation.status == "pass" for result in results))
        output = self.adapter.render_html(self.project, results, live)
        self.assertIn((
            "面包师的“便条”在工作台上。\r\n"
            "面包师的“便条”在&#47;&#47;杯子下面&#47;&#47; &#38; 没有受潮。\r\n"
            "&#39;&#39;陶工的“印记”&#x27;&#x27;\r\n"
            "\\&gt; 阅读看守人的“便条”。\r\n"
            "保持&#39;&#39;面包师的'便条' &#39;&#39;干燥。\r\n"
        ).encode(), output)
        self.assertEqual(self.path.read_bytes(), source)

        _, italic, bold, _, inline_bold = occurrences
        for row, unsafe in (
            (italic, "在{{sc:1:open}}杯子下面{{sc:2:close}} {{sc:3:entity:&}}apos;旁边。"),
            (italic, "在{{sc:1:open}}杯子下面{{sc:2:close}} &apos;旁边。"),
            (bold, "'陶工的印记"),
            (bold, "陶工的印记'"),
            (inline_bold, "保持'{{sc:1:open}}便条{{sc:2:close}}干燥。"),
            (inline_bold, "保持{{sc:1:open}}'便条{{sc:2:close}}干燥。"),
        ):
            with self.subTest(unsafe=unsafe):
                self.assertEqual(self.translated(row, unsafe).validation.status, "block")

        # Frozen occurrences still derive required tokens from their own text.
        legacy_mark = "The potter{{sc:1:entity:'}}s mark"
        legacy = replace(bold, unit=replace(bold.unit, text=legacy_mark), locator=replace(
            bold.locator, locator={**bold.locator.locator, "protected_raw": ["&#x27;"]},
        ))
        self.assertEqual(self.translated(legacy, "陶工的印记").validation.status, "block")
        self.assertEqual(self.translated(legacy, "陶工{{sc:1:entity:'}}的印记").validation.status, "pass")

    def test_escaped_translation_prose_does_not_change_inline_format_structure(self):
        marker = b"Salt &amp; wind.\r\n"
        original_row = b"Keep //both// doors closed &#38; locked.\r\n"
        self.path.write_bytes(self.original.replace(marker, marker + original_row))
        project = self.discover()
        inventory = self.adapter.inventory_candidates(project, InventoryPolicy())
        original_text = "Keep {{sc:1:open}}both{{sc:2:close}} doors closed {{sc:3:entity:&}} locked."
        (candidate,) = [row for row in inventory.candidates if row.unit and row.unit.text == original_text]
        (occurrence,) = self.adapter.extract_occurrences(project, inventory, [candidate.candidate_id])
        translation = "保持{{sc:1:open}}两扇{{sc:2:close}}门关闭 {{sc:3:entity:&}} 上锁 & 确保安全。"
        result = self.translated(occurrence, translation)
        self.assertEqual(result.validation.status, "pass")

        preview = self.adapter.render_html(project, [result], self.adapter.read_live_documents(project))
        expected = "保持//两扇//门关闭 &#38; 上锁 &amp; 确保安全。\r\n".encode("utf-8")
        self.assertEqual(preview, self.original.replace(marker, marker + expected))

    def test_inline_format_allows_translator_spacing_inside_delimiters(self):
        marker = b"Salt &amp; wind.\r\n"
        original_row = b"Keep //both// doors closed.\r\n"
        self.path.write_bytes(self.original.replace(marker, marker + original_row))
        project = self.discover()
        inventory = self.adapter.inventory_candidates(project, InventoryPolicy())
        original_text = "Keep {{sc:1:open}}both{{sc:2:close}} doors closed."
        (candidate,) = [row for row in inventory.candidates if row.unit and row.unit.text == original_text]
        (occurrence,) = self.adapter.extract_occurrences(project, inventory, [candidate.candidate_id])
        result = self.translated(occurrence, "关上{{sc:1:open}} 两扇 {{sc:2:close}}门。")

        preview = self.adapter.render_html(project, [result], self.adapter.read_live_documents(project))
        self.assertEqual(preview, self.original.replace(marker, marker + "关上// 两扇 //门。\r\n".encode()))

    def test_html_entities_in_formatted_references_protect_the_complete_identifier(self):
        marker = b"Salt &amp; wind.\r\n"
        original_row = b"Read //the// &#36;na&#109;e and ?ti&#116;le.\r\n"
        self.path.write_bytes(self.original.replace(marker, marker + original_row))
        project = self.discover()
        inventory = self.adapter.inventory_candidates(project, InventoryPolicy())
        (candidate,) = [row for row in inventory.candidates if row.unit and row.unit.text.startswith("Read ")]
        (occurrence,) = self.adapter.extract_occurrences(project, inventory, [candidate.candidate_id])
        opened, closed, variable, template = (
            "{{sc:1:open}}", "{{sc:2:close}}", "{{sc:3:reference:$name}}", "{{sc:4:reference:?title}}",
        )
        self.assertEqual(placeholders(occurrence.unit.text), (opened, closed, variable, template))
        for unsafe in (
            f"{opened}阅读{closed} {{sc:3:reference:$other}} 和 {template}。",
            f"{opened}阅读{closed} {variable}suffix 和 {template}。",
            f"{opened}阅读{closed} {variable}.property 和 {template}。",
            f"{opened}阅读{closed} {variable} 和 prefix{template}-suffix。",
        ):
            with self.subTest(unsafe=unsafe):
                self.assertEqual(self.translated(occurrence, unsafe).validation.status, "block")
        result = self.translated(occurrence, f"{opened}阅读{closed} {variable} 和 {template}。")
        preview = self.adapter.render_html(project, [result], self.adapter.read_live_documents(project))
        expected = "//阅读// &#36;na&#109;e 和 ?ti&#116;le。\r\n".encode()
        self.assertEqual(preview, self.original.replace(marker, marker + expected))

    def test_underline_delimiters_cannot_change_adjacent_variable_names(self):
        marker = b"Salt &amp; wind.\r\n"
        original_row = b"Read $name __the__ result.\r\nRead &#36;other __this__ result.\r\n"
        self.path.write_bytes(self.original.replace(marker, marker + original_row))
        project = self.discover()
        inventory = self.adapter.inventory_candidates(project, InventoryPolicy())
        choices = [row.candidate_id for row in inventory.candidates if row.unit and row.unit.text.startswith("Read ")]
        normal, encoded = self.adapter.extract_occurrences(project, inventory, choices)
        for occurrence, reference in ((normal, "$name"), (encoded, "{{sc:1:reference:$other}}")):
            opening, closing = placeholders(occurrence.unit.text)[-2:]
            unsafe = self.translated(occurrence, f"读取 {reference}{opening}文字{closing}。")
            self.assertEqual(unsafe.validation.status, "block")
            safe = self.translated(occurrence, f"读取 {reference} {opening}文字{closing}。")
            self.assertEqual(safe.validation.status, "pass")

    def test_standalone_underlines_preserve_reference_boundaries(self):
        marker = b"Salt &amp; wind.\r\n"
        original_row = b"&#95;&#95;Read $name please__\r\n"
        self.path.write_bytes(self.original.replace(marker, marker + original_row))
        project = self.discover()
        inventory = self.adapter.inventory_candidates(project, InventoryPolicy())
        (candidate,) = [row for row in inventory.candidates if row.unit and row.unit.text == "Read $name please"]
        (occurrence,) = self.adapter.extract_occurrences(project, inventory, [candidate.candidate_id])
        live = self.adapter.read_live_documents(project)
        for bad in ("读取 $name", "$name 请读取"):
            result = self.translated(occurrence, bad)
            self.assertEqual(result.validation.status, "block")
            with self.assertRaisesRegex(ValueError, "stale_or_blocked"):
                self.adapter.render_html(project, [result], live)

        result = self.translated(occurrence, "请读取 $name 的内容")
        preview = self.adapter.render_html(project, [result], live)
        expected = "&#95;&#95;请读取 $name 的内容__\r\n".encode()
        self.assertEqual(preview, self.original.replace(marker, marker + expected))

    def test_source_delimiters_cannot_hide_reference_boundaries(self):
        marker = b"Salt &amp; wind.\r\n"
        rows = (
            "Read __the $name__ result.",
            "Read __$name here__.",
            "__Show ?title__",
            "Read //the $name// result.",
        )
        self.path.write_bytes(self.original.replace(marker, marker + ("\r\n".join(rows) + "\r\n").encode()))
        inventory = self.adapter.inventory_candidates(self.discover(), InventoryPolicy())
        literal_rows = [row.unit.text for row in inventory.candidates if row.unit and row.unit.text.startswith(("Read ", "Show "))]
        self.assertEqual(literal_rows, ["Read {{sc:1:open}}the $name{{sc:2:close}} result."])

    def test_complex_or_url_format_stays_outside_translation_scope(self):
        source_rows = (
            "Read https://example.test and http://other.test/about.",
            "Use //server/share// carefully.",
            "///Runs of delimiters///", "//Mixed ''nested'' format//", "//Crossed ''format// still open''",
            "//First////second//", "//First// but //second", "//First// and //123//", "//A label// on https://example.test.",
            "//Open a cross-line region", "Its closing mark is here//",
            "//   //", "//123//", "\\>   ",
            "Ordinary text stays available.",
        )
        marker = b"Salt &amp; wind.\r\n"
        insertion = ("\r\n".join(source_rows) + "\r\n").encode("utf-8")
        self.path.write_bytes(self.original.replace(marker, marker + insertion))
        inventory = self.adapter.inventory_candidates(self.discover(), InventoryPolicy())
        visible = {row.unit.text for row in inventory.candidates if row.unit is not None}
        self.assertIn("Ordinary text stays available.", visible)
        self.assertFalse(visible.intersection(source_rows[:-1]))
        self.assertFalse(any("{{sc:" in text or text in {"Mixed", "First", "Runs of delimiters"} for text in visible))

    def test_literal_wiki_labels_preserve_directions_destinations_and_setters(self):
        marker = b"Salt &amp; wind.\r\n"
        source_rows = (
            b"[[  Keep going! -&gt;  Quiet&#32;Room  ][$route = &quot;left&quot;]]\r\n"
            b"[[Quiet Room&lt;-  Ask them (carefully)  ]]\r\n"
            b"[[ Order the &quot;Full course&quot; | Quiet Room ]]\r\n"
            b'[[Buy a &quot;Puppy pal&quot; cybernetic companion (1000 credits)-&gt;Quiet Room]]\r\n'
            b"[[Rest (50 credits)|Quiet Room]]\r\n"
            b"[[Rest (recover health)|Quiet Room]]\r\n"
            b"[[&quot;Mr. Smith&quot;-&gt;Quiet Room]]\r\n"
            b"[[Wait...|Quiet Room]]\r\n"
            b"[[Stop. Then wait.|Quiet Room]]\r\n"
            b"[[Wait and listen carefully|Quiet Room]]\r\n"
            b"[[East or west gate|Quiet Room]]\r\n"
            b"[[Escape!-&gt;Quiet Room]]\r\n"
            b"[[&quot;Yes, please&quot;|Quiet Room]]\r\n"
            b"[[High &#8211; Low|Quiet Room]]\r\n"
            b"[[Go back (optional)|Quiet Room]]\r\n"
            b"[[&quot;Talk to Isaac&quot;|Quiet Room]]\r\n"
            b"[[&quot;&#39;Gentle&#39;&quot;|Quiet Room]]\r\n"
            b"[['Name with a quoted label'|Quiet Room]]\r\n"
            b"[[Ask about Sector-2|Quiet Room]]\r\n"
            b"[[Retreat \xf0\x9f\x92\x80|Quiet Room]]\r\n"
        )
        self.path.write_bytes(self.original.replace(marker, marker + source_rows))
        project = self.discover()
        inventory = self.adapter.inventory_candidates(project, InventoryPolicy())
        translations = {
            "Keep going!": "继续走！",
            "Ask them (carefully)": "询问他们（小心地）",
            'Order the "Full course"': '点 "全套菜"。',
            'Buy a "Puppy pal" cybernetic companion (1000 credits)': "购买小狗伙伴（1000 信用点）",
            "Rest (50 credits)": "休息（50 信用点）",
            "Rest (recover health)": "休息（恢复体力）",
            "Mr. Smith": "史密斯先生",
            "Wait...": "等一下……",
            "Stop. Then wait.": "停下。然后等一会儿。",
            "Wait and listen carefully": "等等，仔细听",
            "East or west gate": "东门或西门",
            "Escape!": "快逃！",
            "Yes, please": "好的，麻烦了",
            "High – Low": "高档－低档",
            "Go back (optional)": "返回（可选）",
            "Talk to Isaac": "和艾萨克说话",
            "'Gentle'": "‘温柔’",
            "Name with a quoted label": "带引号的标签",
            "Ask about Sector-2": "询问二号区",
            "Retreat 💀": "撤退 💀",
        }
        selected = [row.candidate_id for row in inventory.candidates if row.unit and row.unit.text in translations]
        labels = self.adapter.extract_occurrences(project, inventory, selected)
        self.assertEqual([row.unit.text for row in labels], list(translations))
        live = self.adapter.read_live_documents(project)
        results = [self.translated(row, translations[row.unit.text]) for row in labels]
        preview = self.adapter.render_html(project, results, live)
        replaced = (
            '[[  &quot;继续走！&quot; -&gt;  Quiet&#32;Room  ][$route = &quot;left&quot;]]\r\n'
            '[[Quiet Room&lt;-  &quot;询问他们（小心地）&quot;  ]]\r\n'
            '[[ &quot;点 \\&quot;全套菜\\&quot;。&quot; | Quiet Room ]]\r\n'
            '[[&quot;购买小狗伙伴（1000 信用点）&quot;-&gt;Quiet Room]]\r\n'
            '[[&quot;休息（50 信用点）&quot;|Quiet Room]]\r\n'
            '[[&quot;休息（恢复体力）&quot;|Quiet Room]]\r\n'
            '[[&quot;史密斯先生&quot;-&gt;Quiet Room]]\r\n'
            '[[&quot;等一下……&quot;|Quiet Room]]\r\n'
            '[[&quot;停下。然后等一会儿。&quot;|Quiet Room]]\r\n'
            '[[&quot;等等，仔细听&quot;|Quiet Room]]\r\n'
            '[[&quot;东门或西门&quot;|Quiet Room]]\r\n'
            '[[&quot;快逃！&quot;-&gt;Quiet Room]]\r\n'
            '[[&quot;好的，麻烦了&quot;|Quiet Room]]\r\n'
            '[[&quot;高档－低档&quot;|Quiet Room]]\r\n'
            '[[&quot;返回（可选）&quot;|Quiet Room]]\r\n'
            '[[&quot;和艾萨克说话&quot;|Quiet Room]]\r\n'
            '[[&quot;‘温柔’&quot;|Quiet Room]]\r\n'
            '[[&quot;带引号的标签&quot;|Quiet Room]]\r\n'
            '[[&quot;询问二号区&quot;|Quiet Room]]\r\n'
            '[[&quot;撤退 💀&quot;|Quiet Room]]\r\n'
        ).encode("utf-8")
        self.assertEqual(preview, self.original.replace(marker, marker + replaced))
        self.assertEqual(self.path.read_bytes(), self.original.replace(marker, marker + source_rows))
        for injection in ("改->别处", "改<-别处", "改|别处", "改[[别处", "改]]"):
            with self.subTest(injection=injection):
                result = self.translated(labels[0], injection)
                self.assertEqual(result.validation.status, "block")
                with self.assertRaisesRegex(ValueError, "stale_or_blocked"):
                    self.adapter.render_html(project, [result], live)

    def test_macro_label_escapes_round_trip_inside_each_original_quote_style(self):
        marker = b"Salt &amp; wind.\r\n"
        source_rows = (
            b"&lt;&lt;link &quot;Say \\&quot;yes\\&quot;!&quot;&gt;&gt;&lt;&lt;/link&gt;&gt;\r\n"
            b"&lt;&lt;link 'It\\'s okay'&gt;&gt;&lt;&lt;/link&gt;&gt;\r\n"
            b"&lt;&lt;link &quot;\\'Unstable Genome\\' mode&quot;&gt;&gt;&lt;&lt;/link&gt;&gt;\r\n"
        )
        source = self.original.replace(marker, marker + source_rows)
        self.path.write_bytes(source)
        project = self.discover()
        inventory = self.adapter.inventory_candidates(project, InventoryPolicy())
        live = self.adapter.read_live_documents(project)
        translations = {'Say "yes"!': '说 "好"！', "It's okay": "说 '没事'。", "'Unstable Genome' mode": "进入 '不稳定基因组' 模式"}
        selected = [row.candidate_id for row in inventory.candidates if row.unit and row.unit.text in translations]
        labels = self.adapter.extract_occurrences(project, inventory, selected)
        self.assertEqual([row.unit.text for row in labels], list(translations))
        same = [self.translated(row, row.unit.text) for row in labels]
        self.assertEqual(self.adapter.render_html(project, same, live), source)
        results = [self.translated(row, translations[row.unit.text]) for row in labels]
        replaced = (
            '&lt;&lt;link &quot;说 \\"好\\"！&quot;&gt;&gt;&lt;&lt;/link&gt;&gt;\r\n'
            "&lt;&lt;link '说 \\'没事\\'。'&gt;&gt;&lt;&lt;/link&gt;&gt;\r\n"
            "&lt;&lt;link &quot;进入 '不稳定基因组' 模式&quot;&gt;&gt;&lt;&lt;/link&gt;&gt;\r\n"
        ).encode("utf-8")
        self.assertEqual(self.adapter.render_html(project, results, live), self.original.replace(marker, marker + replaced))

    def test_wiki_expressions_and_unverified_macro_labels_remain_untranslated(self):
        marker = b"Salt &amp; wind.\r\n"
        source_rows = (
            b"[[getLabel()-&gt;Quiet Room]]\r\n"
            b"[[getLabel (&quot;text&quot;)-&gt;Quiet Room]]\r\n"
            b"[[Number (42)-&gt;Quiet Room]]\r\n"
            b'[[either (&quot;Heads&quot;, &quot;Tails&quot;)-&gt;Quiet Room]]\r\n'
            b"[[random (1, 6)-&gt;Quiet Room]]\r\n"
            b"[[pick&#160;(foo - bar, score is ready)-&gt;Quiet Room]]\r\n"
            b"[[choose ('Heads, restore health, Tails', 6)-&gt;Quiet Room]]\r\n"
            b"[[State.label + &quot;!&quot;-&gt;Quiet Room]]\r\n"
            b"[[Missing passage!-&gt;No such passage]]\r\n"
            b"&lt;&lt;link $Label $Destination&gt;&gt;&lt;&lt;/link&gt;&gt;\r\n"
            b"&lt;&lt;link &quot;Check elsewhere&quot; &quot;No such passage&quot;&gt;&gt;&lt;&lt;/link&gt;&gt;\r\n"
        )
        self.path.write_bytes(self.original.replace(marker, marker + source_rows))
        inventory = self.adapter.inventory_candidates(self.discover(), InventoryPolicy())
        visible = {row.unit.text for row in inventory.candidates if row.unit}
        self.assertIn("Salt & wind.", visible)
        for term in (
            "getLabel", "Number (42)", "either (", "random (", "pick\u00a0(", "choose (",
            "State.label", "Missing passage!", "$Label", "Check elsewhere",
        ):
            self.assertFalse(any(term in value for value in visible), term)

    def test_wiki_expression_labels_preserve_neighbouring_prose_and_source(self):
        marker = b"Salt &amp; wind.\r\n"
        expressions = (
            "String . fromCharCode (65)", "new Date ()", "new Date", "foo().bar()",
            'obj [ "fn" ] ()', 'obj [ registry["a|b"] ] (foo(1), name) . label',
            "a ?. b(1).c()", "foo ?. (1, $point, record.field).label", "foo (). result",
            'obj?. ["fn"] (2)', 'obj [ "]][" ] ()', "state . title",
            "format (true, other, lookup(1, 2), table[key])", "new Map (entries).size",
            "lhs = rhs", "lhs to 1", "lhs is false", "points - 1", "left % right", "~ value",
            "typeof value", "not $ready", "delete item . name", "`Score: ${score}`", "score ?? other", "score??0",
            'format ("a, restore health, b", 1)', 'choose ("one", "two")',
            "count += 1", "score --", "- value", "false", "null",
            "prefix, getLabel (1)", "10-getCost (1)", '"Cost: " + getCost(1)',
            'cond ? getLabel(1) : "x"', "(1 + getCost(1))", "a && getLabel()",
            "lookup ([1, {value: getLabel (2)}])", "count = 0x10 + _offset", "/[a-z]+/i.test (label)",
            "(label)", '("Heads")', "42", "1 + 2", '"A" + "B"', "a ? b : c",
            "if (flag) passage()", "either (\"Heads\", \"Tails\")", "random (1, 6)",
            "Rest (recover health, one use)", "Yes/No", "Rest (new Date)", "Rest (score is ready)",
            "Rest ('optional note')", "window", "_title", "Rest (optional) now", "foo. Property", 'Keep "going',
        )
        for expression in expressions:
            with self.subTest(expression=expression):
                link = f"[[{escape(expression, quote=False)}-&gt;Quiet Room]]"
                tail = f"{link}\r\nKeep the existing prose.\r\n".encode()
                source = self.original.replace(marker, marker + tail)
                self.path.write_bytes(source)
                project = self.discover()
                inventory = self.adapter.inventory_candidates(project, InventoryPolicy())
                start = source.decode("utf-8-sig").index(link)
                end = start + len(link)
                (opaque,) = [
                    row for row in inventory.candidates
                    if row.locator.locator["kind"] == "dynamic"
                    and row.locator.locator["start"] == start
                    and row.locator.locator["end"] == end
                ]
                self.assertIsNone(opaque.unit)
                (body,) = [row for row in inventory.candidates if row.unit and row.unit.text == "Keep the existing prose."]
                (occurrence,) = self.adapter.extract_occurrences(project, inventory, [body.candidate_id])
                result = self.translated(occurrence, "保留正文。")
                preview = self.adapter.render_html(project, [result], self.adapter.read_live_documents(project))
                expected = self.original.replace(marker, marker + f"{link}\r\n保留正文。\r\n".encode())
                self.assertEqual(preview, expected)

    def test_explicit_wiki_expressions_survive_literal_choice_writeback(self):
        marker = b"Salt &amp; wind.\r\n"
        dynamic = (
            b'[[innerWidth-&gt;Trip Record]]\r\n'
            b'[[routeName or &quot;Ready&quot;-&gt;Trip Record]]\r\n'
            b'[[Pending|Trip Record]]\r\n'
            b'[[East - West|Trip Record]]\r\n'
            b'[[Morning, Evening|Trip Record]]\r\n'
            b'[[not selected|Trip Record]]\r\n'
            b'[[Wait and listen|Trip Record]]\r\n'
            b'[[East . Gate or West|Trip Record]]\r\n'
            b'[[Talk to Isaac|Trip Record]]\r\n'
        )
        literal = b'[[Open the log-&gt;Trip Record][$seen = true]]\r\nRecord the crossing.\r\n'
        source = self.original.replace(marker, marker + dynamic + literal).replace(
            b'</tw-storydata>', b'<tw-passagedata pid="6" name="Trip Record">Welcome back.</tw-passagedata>\r\n</tw-storydata>'
        ).replace(b'setup.nightWatch = true;', b'window.routeName = "Boarding";')
        self.path.write_bytes(source)
        project = self.discover()
        inventory = self.adapter.inventory_candidates(project, InventoryPolicy())
        start = source.decode('utf-8-sig').index(dynamic.decode())
        dynamic_rows = [row for row in inventory.candidates
                        if start <= row.locator.locator['start'] < start + len(dynamic)]
        self.assertEqual(len(dynamic_rows), 9)
        self.assertTrue(all(row.unit is None and row.locator.locator['kind'] == 'dynamic' for row in dynamic_rows))
        translations = {'Open the log': '打开日志', 'Record the crossing.': '记下行程。'}
        labels = [row.candidate_id for row in inventory.candidates if row.unit and row.unit.text in translations]
        results = [self.translated(row, translations[row.unit.text])
                   for row in self.adapter.extract_occurrences(project, inventory, labels)]
        self.assertEqual(len(results), 2)
        live = self.adapter.read_live_documents(project)
        output = self.adapter.render_html(project, results, live)
        expected = '[[&quot;打开日志&quot;-&gt;Trip Record][$seen = true]]\r\n记下行程。\r\n'.encode()
        self.assertEqual(output, source.replace(literal, expected))

        def change_dynamic_label(plan, sources):
            return {path: [part.replace('innerWidth-&gt;Trip Record', '&quot;Fixed&quot;-&gt;Trip Record')
                           for part in parts] for path, parts in render_writeback_plan(plan, sources).items()}

        with patch('engine_adapters.sugarcube.render_writeback_plan', side_effect=change_dynamic_label):
            with self.assertRaisesRegex(ValueError, 'sugarcube.writeback.structure_changed'):
                self.adapter.render_html(project, results, live)

    def test_rendered_wiki_labels_do_not_mask_unselected_quoted_labels(self):
        marker = b"Salt &amp; wind.\r\n"
        existing = "[[&quot;Heads&quot;|Quiet Room]]"
        self.path.write_bytes(self.original.replace(marker, marker + existing.encode() + b"\r\n"))
        project = self.discover()
        inventory = self.adapter.inventory_candidates(project, InventoryPolicy())
        (choice,) = [row for row in inventory.candidates if row.unit and row.unit.text == "Turn left"]
        (occurrence,) = self.adapter.extract_occurrences(project, inventory, [choice.candidate_id])
        result = self.translated(occurrence, "向左转")
        live = self.adapter.read_live_documents(project)
        preview = self.adapter.render_html(project, [result], live)
        self.assertIn(existing.encode(), preview)
        self.assertIn(b"-&gt;Quiet Room]", preview)

        def change_existing_quote(plan, sources):
            rendered = render_writeback_plan(plan, sources)
            return {path: [part.replace(existing, existing.replace("Heads", "Tails")) for part in parts]
                    for path, parts in rendered.items()}

        with patch("engine_adapters.sugarcube.render_writeback_plan", side_effect=change_existing_quote):
            with self.assertRaisesRegex(ValueError, "structure_changed"):
                self.adapter.render_html(project, [result], live)

    def test_noninteractive_replace_keeps_the_entire_block_outside_writeback(self):
        marker = b"Salt &amp; wind.\r\n"
        markup = (
            '<<replace "#badge">>Read the hidden label.\r\n'
            '<<if $flag>><<replace $panel>>Nested content.<</replace>>'
            '<<else>><<include "Quiet Room">><</if>>\r\n'
            '<<set $bookmark to "<</replace>>">>\r\n<</replace  >>'
        )
        block = escape(markup).encode()
        insertion = (b"The courier reached the gate.\r\n" + block + b"\r\n"
                     b'The lamp is lit.\r\n&lt;&lt;link &quot;Follow the light&quot; &quot;Quiet Room&quot;&gt;&gt;'
                     b'&lt;&lt;set $route to 3&gt;&gt;&lt;&lt;/link&gt;&gt;\r\n')
        source = self.original.replace(marker, marker + insertion)
        self.path.write_bytes(source)
        project = self.discover()
        inventory = self.adapter.inventory_candidates(project, InventoryPolicy())
        translations = {'The courier reached the gate.': '信使到了门口。', 'The lamp is lit.': '灯亮了。',
                        'Follow the light': '跟着灯光走'}
        selected = [row.candidate_id for row in inventory.candidates if row.unit and row.unit.text in translations]
        occurrences = self.adapter.extract_occurrences(project, inventory, selected)
        self.assertEqual([row.unit.text for row in occurrences], list(translations))
        opaque, = [row for row in inventory.candidates
                   if row.evidence.get('detail') == 'sugarcube.markup.opaque_replace']
        address = opaque.locator.locator
        self.assertEqual(source.decode('utf-8-sig')[address['start']:address['end']].encode(), block)
        self.assertIsNone(opaque.unit)
        live = self.adapter.read_live_documents(project)
        self.assertEqual(self.adapter.render_html(project, [
            self.translated(row, row.unit.text) for row in occurrences
        ], live), source)
        results = [self.translated(row, translations[row.unit.text]) for row in occurrences]
        expected = source
        for before, after in translations.items():
            expected = expected.replace(before.encode(), after.encode())
        self.assertEqual(self.adapter.render_html(project, results, live), expected)
        self.assertEqual(self.path.read_bytes(), source)

        def change_payload(plan, sources):
            return {path: [part.replace('Read the hidden label.', 'Changed payload.') for part in parts]
                    for path, parts in render_writeback_plan(plan, sources).items()}

        with patch('engine_adapters.sugarcube.render_writeback_plan', side_effect=change_payload):
            with self.assertRaisesRegex(ValueError, 'sugarcube.writeback.structure_changed'):
                self.adapter.render_html(project, results, live)

    def test_noninteractive_replace_rejects_unbalanced_and_crossed_macro_boundaries(self):
        story = read_story(self.original.decode('utf-8-sig'))
        names = {passage.attributes['name'] for passage in story.passages}
        for markup in (
            '<<replace "#badge">>Unclosed content.',
            '<<replace "#badge">><<replace "#panel">>Only the inner block closes.<</replace>>',
            '<<replace "#badge">>Malformed close.<</replace extra>>',
            '<<if $flag>><<replace "#badge">>Crossed close.<</if>><</replace>>',
            '<<if $flag>><<replace "#badge">><<else>>Crossed arm.<</replace>><</if>>',
            '<<replace "#badge">><<if $flag>>Unclosed child.<</replace>>',
            '<<replace "#badge">>Legacy closer.<<endreplace>>Outside text.<</replace>>',
        ):
            with self.subTest(markup=markup):
                raw = escape(f'Before the block.\n{markup}\nAfter the block.')
                scan = scan_passage(replace(story.passages[0], raw=raw), names)
                region, = scan.regions
                self.assertEqual((region.kind, region.detail), ('unsupported', 'sugarcube.markup.unbalanced_macro'))
                self.assertEqual((region.start, region.end), (0, len(raw)))

    def test_noninteractive_replace_stops_at_ambiguous_macro_arguments(self):
        story = read_story(self.original.decode('utf-8-sig'))
        names = {passage.attributes['name'] for passage in story.passages}
        for nested in ('<<run 1 // >> <</replace>>\n>>', '<<include [[Log >> <</replace>>]]>>'):
            with self.subTest(nested=nested):
                raw = escape(f'Before. <<replace "#badge">>{nested} Still inside.')
                scan = scan_passage(replace(story.passages[0], raw=raw), names)
                region, = scan.regions
                self.assertEqual((region.kind, region.detail), ('unsupported', 'sugarcube.markup.unsupported_syntax'))
                self.assertEqual((region.start, region.end), (0, len(raw)))

    def test_noninteractive_replace_retains_surrounding_branch_context(self):
        story = read_story(self.original.decode('utf-8-sig'))
        names = {passage.attributes['name'] for passage in story.passages}
        raw = escape('<<if $signal>>Before the update.\n<<replace $badge>>Counter text.<</replace>>\n'
                     'After the update.<<else>>No update was sent.<</if>>')
        scan = scan_passage(replace(story.passages[0], raw=raw), names)
        visible = [(region.text, region.branches[0].kind) for region in scan.regions if region.translatable]
        self.assertEqual(visible, [('Before the update.', 'if'), ('After the update.', 'if'),
                                   ('No update was sent.', 'else')])
        self.assertEqual([event.kind for event in scan.events], ['opaque'])

    def test_literal_prose_around_link_replace_including_known_passage(self):
        marker = b"Salt &amp; wind.\r\n"
        quoted = (b'&lt;&lt;replace &quot;#panel&quot;&gt;&gt;\r\n'
                  b'&lt;&lt;include &quot;Quiet Room&quot;&gt;&gt;\r\n&lt;&lt;/replace&gt;&gt;')
        bare = (b'&lt;&lt;replace #panel&gt;&gt;'
                b'&lt;&lt;include &quot;Quiet Room&quot;&gt;&gt;&lt;&lt;/replace&gt;&gt;')
        insertion = (b'&lt;&lt;link &quot;Open the panel&quot;&gt;&gt;' + quoted + b'&lt;&lt;/link&gt;&gt;\r\n'
                     b'&lt;&lt;link &quot;Refresh the panel&quot;&gt;&gt;' + bare + b'&lt;&lt;/link&gt;&gt;\r\n'
                     b'The emergency light is on.\r\n')
        source = self.original.replace(marker, marker + insertion)
        self.path.write_bytes(source)
        project = self.discover()
        inventory = self.adapter.inventory_candidates(project, InventoryPolicy())
        translations = {'Open the panel': '打开面板', 'Refresh the panel': '刷新面板',
                        'The emergency light is on.': '应急灯亮了。'}
        selected = [row.candidate_id for row in inventory.candidates if row.unit and row.unit.text in translations]
        results = [self.translated(row, translations[row.unit.text])
                   for row in self.adapter.extract_occurrences(project, inventory, selected)]
        self.assertEqual(len(results), 3)
        blocks = [row for row in inventory.candidates
                  if row.evidence.get('detail') == 'sugarcube.markup.opaque_replace_include']
        self.assertEqual([row.classification for row in blocks], ['unsupported', 'unsupported'])
        live = self.adapter.read_live_documents(project)
        output = self.adapter.render_html(project, results, live)
        expected = source
        for before, after in translations.items():
            expected = expected.replace(before.encode(), after.encode())
        self.assertEqual(output, expected)
        self.assertEqual(self.path.read_bytes(), source)

        def change_selector(plan, sources):
            return {path: [part.replace('#panel', '#other') for part in parts]
                    for path, parts in render_writeback_plan(plan, sources).items()}

        with patch('engine_adapters.sugarcube.render_writeback_plan', side_effect=change_selector):
            with self.assertRaisesRegex(ValueError, 'sugarcube.writeback.structure_changed'):
                self.adapter.render_html(project, results, live)

        for changed in (quoted.replace(b'#panel', b'$panel'),
                        quoted.replace(b'Quiet Room', b'Unknown Room'),
                        quoted.replace(b'&lt;&lt;/replace', b'Unverified prose. &lt;&lt;/replace')):
            with self.subTest(changed=changed):
                self.path.write_bytes(source.replace(quoted, changed))
                candidates = self.adapter.inventory_candidates(self.discover(), InventoryPolicy()).candidates
                self.assertFalse(any(row.unit and row.unit.text in translations for row in candidates))

    def test_translation_must_preserve_context_and_validation(self):
        (wiki,) = self.occurrences("Turn left")
        (macro,) = self.occurrences("Wait here")
        (body,) = self.occurrences("Salt & wind.")
        for occurrence, translation in (
            (wiki, "改变|Start"),
            (wiki, "改变]]"),
            (macro, '换个<<print $name>>标签'),
            (body, "<<print $name>>"),
            (body, "带有\u2028换行"),
            (body, "&lt;隐藏标记"),
            (body, "$name 来了"),
            (body, "无效\ud800字符"),
        ):
            with self.subTest(translation=translation):
                result = self.translated(occurrence, translation)
                self.assertEqual(result.validation.status, "block")
                with self.assertRaisesRegex(ValueError, "stale_or_blocked"):
                    self.adapter.render_html(self.project, [result], self.live)
        sound = self.translated(body, "海上的风")
        with self.assertRaisesRegex(ValueError, "stale_or_blocked"):
            self.adapter.render_html(
                self.project, [replace(sound, translated_text="另一段话")], self.live
            )
        with self.assertRaisesRegex(ValueError, "duplicate_approval"):
            self.adapter.render_html(self.project, [sound, sound], self.live)
        # This only becomes a SugarCube heading in its actual line context.
        with self.assertRaisesRegex(ValueError, "structure_changed"):
            self.adapter.render_html(self.project, [self.translated(body, "! 改变")], self.live)

    def test_on_disk_source_drift_and_forged_live_documents_block(self):
        (occurrence,) = self.occurrences("Night Watch")
        chosen = self.translated(occurrence, "守夜")
        forged = replace(self.live[0], content=self.original.replace(b"Salt", b"Gold"))
        with self.assertRaisesRegex(ValueError, "source.stale"):
            self.adapter.render_html(self.project, [chosen], (forged,))
        self.path.write_bytes(forged.content)
        self.assertEqual(self.coverage()[0].coverage_status, "block")
        with self.assertRaisesRegex(ValueError, "source.stale"):
            self.adapter.render_html(self.project, [chosen], self.live)
        relocation = self.adapter.relocate_occurrences(
            self.project, (occurrence,), self.adapter.read_live_documents(self.project)
        )
        self.assertEqual(relocation.unresolved_occurrence_ids, (occurrence.occurrence_id,))

    def test_unsupported_version_and_invalid_outer_structure(self):
        for original, replacement, code in (
            (b"2.37.3", b"2.37.2", "unsupported_format"),
            (b'creator="Twine"', b'creator="Tweego"', "unsupported_format"),
            (b'pid="2"', b'pid="1"', "invalid_passage_identity"),
            (b'startnode="1"', b'startnode="9"', "invalid_passage_identity"),
            (b"&lt;h1&gt;Night Watch", b"<h1>Night Watch", "unescaped_passage_markup"),
        ):
            with self.subTest(code=code):
                self.path.write_bytes(self.original.replace(original, replacement))
                with self.assertRaisesRegex(ValueError, code):
                    self.discover()
