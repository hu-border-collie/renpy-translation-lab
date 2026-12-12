"""Offline cross-passage evidence checks using original SugarCube prose."""

from html import escape
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from engine_adapters.contracts import InventoryPolicy, ProjectDiscoveryRequest, ValidatedTranslation
from engine_adapters.sugarcube import SugarCubeAdapter
from quality_review.quality_report_export import render_quality_report_html
from quality_review.sugarcube_body_mismatch import find_body_mismatches


FIXTURE = Path(__file__).resolve().parents[1] / 'fixtures' / 'sugarcube_2373' / 'short_event.html'
KEY = 'A brass key was hidden in a chipped porcelain vase.'
LAMP = 'The green light blinked twice across the water.'
PUMP = 'The engineer shut down the pump before breakfast.'
CARGO = 'Three sacks of flour were missing from the freight car.'
KEY_ZH = '那把失踪多年的黄铜钥匙就藏在大厅角落里那个缺了口的白瓷花瓶中。'
KEY_ALT = '那把失踪多年的黄铜钥匙就藏在大厅角落里一只缺口的白瓷花瓶中。'
LAMP_ZH = '河岸对面那座古老的塔楼顶端亮起一盏绿色的灯，朝着水面闪烁了两次。'
LAMP_ALT = '河岸对面的古老塔楼顶端亮起一盏绿色的灯，朝着水面闪烁了两下。'
ORIGINAL = [(KEY, KEY_ZH), (LAMP, LAMP_ZH)]
COPIED = [(PUMP, KEY_ALT), (CARGO, LAMP_ALT)]


class SugarCubeBodyMismatchTests(unittest.TestCase):
    def findings(self, *pages, reverse=False):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / 'story.html'
            extra = []
            translations = {}
            for pid, page in enumerate(pages, 3):
                body = '\n'.join(escape(text) for text, _ in page)
                extra.append(f'<tw-passagedata pid="{pid}" name="Room {pid}">{body}</tw-passagedata>')
                translations.update({(str(pid), text): zh for text, zh in page})
            source.write_text(FIXTURE.read_text(encoding='utf-8').replace(
                '</tw-storydata>', '\n'.join(extra) + '</tw-storydata>',
            ), encoding='utf-8')
            adapter = SugarCubeAdapter()
            project = adapter.discover_project(ProjectDiscoveryRequest(str(source), '', 'zh-CN'))
            inventory = adapter.inventory_candidates(project, InventoryPolicy())
            ids = [c.candidate_id for c in inventory.candidates if c.classification == 'translatable']
            rows = []
            for occ in adapter.extract_occurrences(project, inventory, ids):
                key = (occ.locator.locator['passage_id'], occ.unit.text)
                zh = translations.get(key, occ.unit.text)
                validation = adapter.validate_translation(occ, zh)
                self.assertEqual(validation.status, 'pass')
                rows.append(ValidatedTranslation(occ, zh, validation))
            return find_body_mismatches(project, reversed(rows) if reverse else rows)

    def test_parallel_near_matches_include_both_texts_and_survive_result_reordering(self):
        alerts = self.findings(ORIGINAL, COPIED)
        self.assertEqual(len(alerts), 2)
        self.assertEqual(alerts, self.findings(ORIGINAL, COPIED, reverse=True))
        for alert in alerts:
            self.assertEqual(alert['disposition'], 'warning')
            data = json.loads(alert['evidence'])
            self.assertEqual(data['signal'], 'similar_cross_passage')
            self.assertEqual(data['matched']['translation'], KEY_ZH if alert['source'] == PUMP else LAMP_ZH)
            self.assertNotEqual(data['supporting_match']['target_id'], alert['item_id'])
            self.assertGreater(data['similarity'], 0.8)
        document = render_quality_report_html(alerts)
        self.assertIn('对照译文', document)
        self.assertIn(KEY_ZH, document)
        self.assertIn('同序佐证', document)

    def test_exact_and_near_can_support_each_other_across_page_boundaries(self):
        pages = [ORIGINAL[:1], ORIGINAL[1:], [(PUMP, KEY_ZH)], COPIED[1:]]
        self.assertEqual(len(self.findings(*pages)), 2)
        self.assertEqual(self.findings(*pages[:-1], [(CARGO, '车厢里少了三袋面粉。')]), [])

    def test_support_can_span_intervening_choices_but_not_distant_passages(self):
        middle = [(f'The courier passed marker {n}.', '继续') for n in range(130)]
        interrupted = ORIGINAL[:1] + middle[:12] + ORIGINAL[1:]
        self.assertEqual(len(self.findings(interrupted, COPIED)), 2)
        self.assertEqual(self.findings(ORIGINAL, middle, COPIED), [])
        self.assertEqual(self.findings(ORIGINAL[:1], middle[:12], ORIGINAL[1:], COPIED), [])

    def test_two_weak_pairs_need_a_stronger_witness(self):
        weak_key = KEY_ZH[:20] + '架子上摆放着的木箱里。'
        weak_lamp = LAMP_ZH[:22] + '给远方的船队指明了方向。'
        self.assertEqual(self.findings(ORIGINAL, [(PUMP, weak_key), (CARGO, weak_lamp)]), [])
        for copy in ([(PUMP, weak_key), COPIED[1]], [COPIED[0], (CARGO, weak_lamp)]):
            with self.subTest(copy=copy):
                self.assertEqual(len(self.findings(ORIGINAL, copy)), 2)

    def test_isolated_reversed_ambiguous_and_same_source_matches_are_quiet(self):
        for pages in (
            (ORIGINAL, COPIED[:1]),
            (ORIGINAL, COPIED[::-1]),
            (ORIGINAL, COPIED, [('The last glacier melted in early spring.', KEY_ALT)]),
            (ORIGINAL, [(KEY, KEY_ALT), COPIED[1]]),
            (ORIGINAL, [('A brass key was hidden in a blue porcelain vase.', KEY_ALT), COPIED[1]]),
            (ORIGINAL + COPIED,),
            ([(KEY, '继续'), ORIGINAL[1]], [(PUMP, '继续'), COPIED[1]]),
        ):
            with self.subTest(pages=pages):
                self.assertEqual(self.findings(*pages), [])
