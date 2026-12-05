import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from quality_review import final_review_llm, translation_plan, translation_quality


class GlossaryMatchingTests(unittest.TestCase):
    def test_glossary_check_shields_mixed_targets_and_assigns_each_residual_span_once(self):
        cases = (
            ({'VIP': 'VIP会员'}, 'Your VIP card is ready.', '你的VIP会员卡已就绪。', []),
            ({'VIP': 'VIP会员'}, 'Your VIP card is ready, VIP.', '你的VIP会员卡好了，VIP。',
             [{'source': 'VIP', 'target': 'VIP会员'}]),
            ({'Credits': '鸣谢', 'credits': '积分'}, 'Credits and credits.', '鸣谢和 credits。',
             [{'source': 'credits', 'target': '积分'}]),
            ({'Credits': '鸣谢', 'credits': '积分'}, 'Credits only.', '鸣谢和 credits。',
             [{'source': 'credits', 'target': '积分'}]),
            ({'VIP': 'VIP会员', 'Pass': 'VIP会员卡'}, 'VIP and Pass.', '这张VIP会员卡。',
             []),
            ({'Artificial Intelligence': 'AI', 'AI Lab': '人工智能实验室'},
             'Artificial Intelligence and AI Lab.', 'AI 和 AI Lab。',
             [{'source': 'AI Lab', 'target': '人工智能实验室'}]),
            ({'Pass': 'VIP会员', 'XVIP': '贵宾卡'}, 'Pass and XVIP.', '这是XVIP会员。',
             [{'source': 'XVIP', 'target': '贵宾卡'}]),
            ({'Pass': '会员AI', 'AIX': '贵宾卡'}, 'Pass and AIX.', '这是会员AIX。',
             [{'source': 'AIX', 'target': '贵宾卡'}]),
        )
        for glossary, source, translation, expected in cases:
            with self.subTest(source=source, translation=translation):
                self.assertEqual(translation_quality.check_glossary_term_not_applied(
                    {'source': source, 'translation': translation}, glossary,
                ), expected)

    def test_mechanical_check_ignores_placeholders_and_preserve_rules_but_reports_mixed_residue(self):
        from engine_adapters.sugarcube_markup import quality_placeholder_spans

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'glossary.json'
            path.write_text(json.dumps({
                'normalize_map': {'Credits': '积分', 'us': '我们'}, 'preserve_terms': ['US'],
            }), encoding='utf-8')
            terms = translation_quality.load_glossary_map(path)
            cases = (
                ('Balance: [credits]', '余额：[credits]', False, []),
                ('credits: {color=credits}[wallet[credits]]{/color} %(credits)d',
                 '积分：{color=credits}[wallet[credits]]{/color} %(credits)d', False, []),
                ('US helped us.', 'US 帮了忙。', False, []),
                ('Credits: $credits <<print _card.credits>> {{sc:1:reference:$credits}}',
                 '积分：$credits <<print _card.credits>> {{sc:1:reference:$credits}}', True, []),
                ('Credits in [credits]', '积分，另有 [credits]。', True, ['Credits']),
                ('credits, then credits', '积分，然后是 credits。', False, ['Credits']),
            )
            for source, translation, sugarcube, expected in cases:
                with self.subTest(source=source):
                    subject = {'source': source, 'translation': translation}
                    if sugarcube:
                        subject.update(source_placeholder_spans=quality_placeholder_spans(source),
                                       translation_placeholder_spans=quality_placeholder_spans(translation))
                    findings = translation_quality.check_glossary_term_not_applied(subject, terms)
                    self.assertEqual([finding['source'] for finding in findings], expected)

    def test_boundaries_for_words_apostrophes_and_hyphens(self):
        mapping = {
            'Credits': '积分', "Captain's Quarters": '舰长室', 'Tech-Priest': '技术祭司',
            'Tech': '技术', 'Priest': '祭司', 'credit': '信用', 'art': '艺术',
        }
        hits = translation_plan.retrieve_lexical_glossary_hits([{'text': (
            "The heart starts at 'credits' in the captain's quarters with TECH-PRIEST. "
            "uncredits credits_bonus credits-based captain's quarterskeeper tech-priesthood"
        )}], mapping)
        self.assertEqual({hit['source'] for hit in hits}, {"Captain's Quarters", 'Credits', 'Tech-Priest'})

    def test_acronyms_and_explicit_booleans(self):
        acronyms = ['AI', 'US', 'IT', 'ID', 'HP', 'MP', 'NPC']
        glossary = dict(preserve_terms=acronyms, normalize_map={'Badge': '徽章'})
        self.assertEqual(translation_plan.retrieve_lexical_glossary_hits(
            [{'text': 'ai us it id hp mp npc'}], **glossary,
        ), [])
        self.assertEqual([hit['source'] for hit in translation_plan.retrieve_lexical_glossary_hits(
            [{'text': 'id badge AI IDs'}], case_sensitive={'ID': False, 'Badge': True}, **glossary,
        )], ['AI', 'ID'])

    def test_exact_spelling_wins_equivalent_aliases_and_longer_terms_win_overlaps(self):
        mapping = {'Credits': '积分', 'credits': '积分', 'Gate': '大门', 'North Gate': '北门'}
        for spelling in ('credits', 'Credits'):
            with self.subTest(spelling=spelling):
                hits = translation_plan.retrieve_lexical_glossary_hits(
                    [{'text': f'{spelling.upper()}, {spelling}, {spelling}. At the north gate.'}], mapping,
                )
                self.assertEqual({hit['source'] for hit in hits}, {spelling, 'North Gate'})
                self.assertEqual(len(hits), 2)
        hits = translation_plan.retrieve_lexical_glossary_hits([{'text': 'At the north gate and a gate.'}], mapping)
        self.assertEqual({hit['source'] for hit in hits}, {'Gate', 'North Gate'})

    def test_exact_matches_can_choose_different_explicit_translations(self):
        hits = translation_plan.retrieve_lexical_glossary_hits(
            [{'text': 'Credits and credits.'}], {'Credits': '鸣谢', 'credits': '积分'},
        )
        self.assertEqual([(hit['source'], hit['target']) for hit in hits], [('Credits', '鸣谢'), ('credits', '积分')])

    def test_renpy_batch_english_allowance_keeps_glossary_case_policy(self):
        import gemini_translate_batch as batch

        with (
            patch.object(batch.legacy, 'PRESERVE_TERMS', {'US'}),
            patch.object(batch.legacy, 'PRESERVE_TERMS_LOWER', {'us'}),
            patch.object(batch, 'get_rag_store', return_value=None),
            patch.object(batch, '_RAG_PRESERVED_TERMS_CACHE', None),
            patch.object(batch, '_RAG_PRESERVED_TERMS_CACHE_KEY', None),
        ):
            self.assertTrue(batch.allow_non_chinese_repair_translation('US', 'US'))
            self.assertFalse(batch.allow_non_chinese_repair_translation('us', 'us'))
            terms = batch.collect_chunk_known_terms({'glossary_hits': [{'source': 'AI', 'target': 'AI'}]})
            self.assertTrue(batch.legacy.allow_non_chinese_term_translation('AI', 'AI', known_terms=terms))
            self.assertFalse(batch.legacy.allow_non_chinese_term_translation('ai', 'ai', known_terms=terms))

    def test_renpy_prompt_mechanical_check_and_final_review_agree(self):
        source = 'The north gate costs credits. Do us a favor.'
        mapping = {'Gate': '门', 'Credits': '积分', 'US': '美国'}
        preserve = ['North Gate']
        target = 'north gate，花费 credits。'
        jobs = [{'file_rel_path': 'scene.rpy', 'tasks': [{'id': 'line', 'line': 1, 'text': source}]}]
        for strategy in (translation_plan.STRATEGY_SYNC, translation_plan.STRATEGY_GEMINI_BATCH):
            with self.subTest(strategy=strategy):
                built = translation_plan.build_translation_plan(
                    jobs, source_identity={'engine': 'renpy'}, execution_strategy=strategy,
                    normalize_map=mapping, preserve_terms=preserve,
                )
                prompt = built.requests[0].user_prompt
                self.assertIn('Credits -> 积分', prompt)
                self.assertNotIn('Gate -> 门', prompt)
                self.assertNotIn('US -> 美国', prompt)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'glossary.json'
            data = {'normalize_map': mapping, 'preserve_terms': preserve}
            path.write_text(json.dumps(data), encoding='utf-8')
            glossary = translation_quality.load_glossary_map(path)
            self.assertEqual(translation_quality.check_glossary_term_not_applied(
                {'source': source, 'translation': target}, glossary,
            ), [{'source': 'Credits', 'target': '积分'}])
            data['case_sensitive'] = {'Credits': True}
            path.write_text(json.dumps(data), encoding='utf-8')
            exact = translation_quality.load_glossary_map(path)
            self.assertNotEqual(translation_quality.glossary_digest(glossary), translation_quality.glossary_digest(exact))
            self.assertEqual(translation_quality.check_glossary_term_not_applied(
                {'source': source, 'translation': target}, exact,
            ), [])
        self.assertEqual(final_review_llm.glossary_hits_for_unit({'items': [{'source': source}]}, [
            *({'source': k, 'target': v} for k, v in mapping.items()),
            {'source': 'North Gate', 'target': 'North Gate', 'kind': 'preserve'},
        ]), [{'source': 'Credits', 'target': '积分'}, {'source': 'North Gate', 'target': 'North Gate'}])


if __name__ == '__main__':
    unittest.main()
