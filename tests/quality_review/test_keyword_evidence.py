"""Unit and integration tests for keyword evidence grounding and quarantine (#736)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import gemini_translate_batch as batch_mod
from quality_review import keyword_evidence, keyword_glossary_merge, translation_core


class KeywordEvidenceUnitTests(unittest.TestCase):
    def _mv_units(self):
        return [
            {
                'id': 's1',
                'file_rel_path': 'data/Map901.json',
                'text': 'Bring the Copper Compass home.',
                'metadata': {'source_locator': 'events[1].list[0]'},
            },
            {
                'id': 's2',
                'file_rel_path': 'data/Map901.json',
                'text': r'Meet at \C[2]Lantern Keep\C[0] before dusk.',
                'metadata': {'source_locator': 'events[1].list[1]'},
            },
            {
                'id': 's3',
                'file_rel_path': 'data/Map901.json',
                'text': 'Those copper compasses gleam inside {i}Lantern Keep{/i}.',
                'metadata': {'source_locator': 'events[1].list[2]'},
            },
            {
                'id': 's4',
                'file_rel_path': 'data/Map901.json',
                'text': 'Inspect logs/debug.log for clues.',
                'metadata': {'source_locator': 'events[1].list[3]'},
            },
        ]

    def test_legacy_unindexed_requires_grounding_without_fabricating_citations(self):
        candidates = [
            dict(source=term, suggested_target='fixture', category='item',
                 confidence=0.9, evidence='s1')
            for term in ('data/Map901.json', 'Invented Artifact', 'Copper Compass', 'logs/debug.log')
        ]
        for payload in (candidates, {'keywords': candidates}, {'items': candidates}):
            with self.subTest(envelope=type(payload)):
                report = translation_core.validate_model_response(
                    payload, mode=translation_core.MODE_KEYWORD_EXTRACTION,
                    expected_units=self._mv_units(),
                )
                self.assertEqual([item['source'] for item in report.items],
                                 ['Copper Compass', 'logs/debug.log'])
                self.assertEqual(report.items[0]['source_item_ids'], [])
                self.assertEqual(report.items[1]['source_item_ids'], [])
                self.assertEqual(len(report.metadata['quarantined_candidates']), 2)
                self.assertFalse(report.metadata['chunk_retry_required'])

    def test_prompt_and_schema_separate_term_from_path_metadata(self):
        units = translation_core.units_from_items(self._mv_units(), translation_core.MODE_KEYWORD_EXTRACTION)
        sys_inst = translation_core.build_keyword_system_instruction(max_candidates_per_chunk=8)
        user_prompt = translation_core.build_keyword_user_prompt(units)
        schema = translation_core.build_keyword_schema(8)
        self.assertIn('data/Map901.json', sys_inst)
        self.assertIn('Copper Compass', sys_inst)
        self.assertIn('Lantern Keep', sys_inst)
        self.assertIn(r'\C[2]Copper Compass\C[0]', sys_inst)
        self.assertIn('extracted from `text` only', user_prompt)
        props = schema['properties']['candidates']['items']['properties']
        self.assertIn('description', props['source'])
        self.assertIn('never a file path', props['source']['description'])
        self.assertEqual(schema['additionalProperties'], False)

    def test_path_misfilled_as_source_is_quarantined_without_chunk_retry(self):
        report = translation_core.validate_model_response(
            {
                'candidates': [
                    {
                        'source': 'data/Map901.json',
                        'suggested_target': '铜罗盘',
                        'category': 'item',
                        'confidence': 0.9,
                        'evidence': 's1',
                        'source_item_ids': ['s1'],
                    },
                    {
                        'source': 'Copper Compass',
                        'suggested_target': '铜罗盘',
                        'category': 'item',
                        'confidence': 0.95,
                        'evidence': 's1',
                        'source_item_ids': ['s1'],
                    },
                ],
                'chunk_summary': '玩家要带回铜罗盘。',
                'summary_evidence_item_ids': ['s1'],
            },
            mode=translation_core.MODE_KEYWORD_EXTRACTION,
            expected_units=self._mv_units(),
        )
        self.assertTrue(report.complete)
        self.assertFalse(report.metadata['chunk_retry_required'])
        self.assertEqual([item['source'] for item in report.items], ['Copper Compass'])
        self.assertEqual(report.metadata['chunk_summary'], '玩家要带回铜罗盘。')
        quarantined = report.metadata['quarantined_candidates']
        self.assertEqual(len(quarantined), 1)
        self.assertEqual(quarantined[0]['source'], 'data/Map901.json')
        self.assertIn(keyword_evidence.REASON_SOURCE_IS_FILE_PATH, quarantined[0]['quarantine_reasons'])

    def test_mixed_locator_metadata_and_unknown_ids_are_quarantined(self):
        report = translation_core.validate_model_response(
            {
                'candidates': [
                    {
                        'source': 'data/Map901.json: Copper Compass',
                        'suggested_target': '铜罗盘',
                        'category': 'item',
                        'confidence': 0.8,
                        'evidence': 's1',
                        'source_item_ids': ['s1'],
                    },
                    {
                        'source': 'Lantern Keep',
                        'suggested_target': '灯笼堡',
                        'category': 'place',
                        'confidence': 0.8,
                        'evidence': 's2',
                        'source_item_ids': ['unknown-id'],
                    },
                ],
                'chunk_summary': '摘要',
                'summary_evidence_item_ids': ['s1', 'bad-summary-id'],
            },
            mode=translation_core.MODE_KEYWORD_EXTRACTION,
            expected_units=self._mv_units(),
        )
        self.assertTrue(report.complete)
        self.assertEqual(report.metadata['summary_evidence_item_ids'], ['s1'])
        self.assertIn(keyword_evidence.DIAG_PARTIAL_UNKNOWN_SUMMARY_ID, report.diagnostic_counts())
        quarantined = {item['source']: item for item in report.metadata['quarantined_candidates']}
        self.assertIn(
            keyword_evidence.REASON_SOURCE_CONTAINS_LOCATOR,
            quarantined['data/Map901.json: Copper Compass']['quarantine_reasons'],
        )
        self.assertIn(
            keyword_evidence.REASON_UNKNOWN_SOURCE_ITEM_ID,
            quarantined['Lantern Keep']['quarantine_reasons'],
        )
        self.assertEqual(quarantined['Lantern Keep']['suggested_item_ids'], ['s2', 's3'])

    def test_control_codes_inflection_compound_and_literal_path_are_accepted(self):
        report = translation_core.validate_model_response(
            {
                'candidates': [
                    {
                        'source': 'lantern keep',
                        'suggested_target': '灯笼堡',
                        'category': 'place',
                        'confidence': 0.9,
                        'evidence': 's2',
                        'source_item_ids': ['s2'],
                    },
                    {
                        'source': 'copper compass',
                        'suggested_target': '铜罗盘',
                        'category': 'item',
                        'confidence': 0.9,
                        'evidence': 's3',
                        'source_item_ids': ['s1', 's3', 'extra-unknown'],
                    },
                    {
                        'source': 'logs/debug.log',
                        'suggested_target': 'logs/debug.log',
                        'category': 'other',
                        'confidence': 0.7,
                        'evidence': 's4',
                        'source_item_ids': ['s4'],
                    },
                ],
                'chunk_summary': '包含控制码、词形变化与真实路径文本。',
                'summary_evidence_item_ids': ['s2', 's4'],
            },
            mode=translation_core.MODE_KEYWORD_EXTRACTION,
            expected_units=self._mv_units(),
        )
        self.assertTrue(report.complete)
        self.assertEqual(len(report.items), 3)
        self.assertEqual(report.metadata['quarantined_candidates'], [])
        compass = next(item for item in report.items if item['source'].lower() == 'copper compass')
        self.assertEqual(compass['source_item_ids'], ['s1', 's3'])
        self.assertIn(keyword_evidence.DIAG_PARTIAL_UNKNOWN_SOURCE_ID, report.diagnostic_counts())

    def test_short_ascii_term_uses_word_boundary(self):
        self.assertFalse(keyword_evidence.term_supported_by_text('as', 'Bring the Copper Compass home.'))
        self.assertTrue(keyword_evidence.term_supported_by_text('as', 'Act as the guide.'))

    def test_unparseable_chunk_requires_whole_chunk_retry(self):
        report = translation_core.validate_model_response(
            {'unexpected': 'payload'},
            mode=translation_core.MODE_KEYWORD_EXTRACTION,
            expected_units=self._mv_units(),
        )
        self.assertFalse(report.complete)
        self.assertTrue(report.metadata['chunk_retry_required'])
        self.assertEqual(report.metadata['chunk_retry_reason'], translation_core.CONTRACT_ENVELOPE_MISSING)

    def test_offline_review_does_not_mutate_package_and_glossary_blocks_quarantined(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / 'pkg'
            pkg.mkdir()
            out_dir = root / 'offline_review'
            result_path = pkg / 'results.jsonl'
            manifest_path = pkg / 'manifest.json'
            response_text = json.dumps({
                'candidates': [
                    {
                        'source': 'data/Map901.json',
                        'suggested_target': '铜罗盘',
                        'category': 'item',
                        'confidence': 0.9,
                        'evidence': 's1',
                        'source_item_ids': ['s1'],
                    },
                    {
                        'source': 'Copper Compass',
                        'suggested_target': '铜罗盘',
                        'category': 'item',
                        'confidence': 0.95,
                        'evidence': 's1',
                        'source_item_ids': ['s1'],
                    },
                ],
                'chunk_summary': '提到铜罗盘。',
                'summary_evidence_item_ids': ['s1'],
            }, ensure_ascii=False)
            result_path.write_text(
                json.dumps({
                    'key': 'kw-1',
                    'response': {'candidates': [{'content': {'parts': [{'text': response_text}]}}]},
                }, ensure_ascii=False) + '\n',
                encoding='utf-8',
            )
            manifest_path.write_text(
                json.dumps({
                    'version': 2,
                    'mode': batch_mod.MANIFEST_MODE_KEYWORD_EXTRACTION,
                    'result_jsonl_path': str(result_path),
                    'sync_summary': {'whole_chunk_retry_requests': 1, 'retry_reason_counts': {'response_json_invalid': 1}},
                    'chunks': [{
                        'key': 'kw-1',
                        'file_rel_path': 'data/Map901.json',
                        'chunk_index': 1,
                        'items': [{'id': 's1', 'file_rel_path': 'data/Map901.json', 'text': 'Bring the Copper Compass home.'}],
                    }],
                }, ensure_ascii=False),
                encoding='utf-8',
            )
            manifest_before = manifest_path.read_text(encoding='utf-8')
            results_before = result_path.read_text(encoding='utf-8')

            with (
                mock.patch.object(batch_mod.legacy, 'current_project_engine', return_value='renpy'),
                mock.patch.object(batch_mod, 'run_sync_request') as dispatch,
            ):
                review = batch_mod.review_keyword_candidates(str(manifest_path), output_dir=str(out_dir))
            dispatch.assert_not_called()
            self.assertEqual(manifest_path.read_text(encoding='utf-8'), manifest_before)
            self.assertEqual(result_path.read_text(encoding='utf-8'), results_before)
            self.assertEqual(review['valid_candidates'], 1)
            self.assertEqual(review['quarantined_candidates'], 1)
            self.assertEqual(review['summary']['whole_chunk_retry_requests'], 1)

            glossary_path = root / 'glossary.json'
            glossary_path.write_text('{"preserve_terms":[],"normalize_map":{},"non_translatable_terms":[]}', encoding='utf-8')
            summary = keyword_glossary_merge.merge_keywords_to_glossary(
                review['review_jsonl_path'],
                str(glossary_path),
                dry_run=True,
                allow_history_review=True,
            )
            self.assertEqual(summary.accepted, 0)
            self.assertEqual(summary.skipped_quarantined, 1)


if __name__ == '__main__':
    unittest.main()
