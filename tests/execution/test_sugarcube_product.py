"""Original short event through the public SugarCube CLI and durable artifacts."""

from contextlib import ExitStack, chdir, redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import datetime, timedelta
from hashlib import sha256
from html import escape
from io import StringIO
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest import mock

import gemini_translate_batch as batch
import translator_runtime as runtime
from engine_adapters import SugarCubeAdapter
from engine_adapters.sugarcube_markup import read_story
from execution.durable_sync_executor import ProviderFailure
from execution.sync_run_contracts import ErrorCategory
from execution.sync_run_store import SyncRunStore
from tests.support.fake_gemini_batch import FakeGeminiBatch
from tests.support.sugarcube_l10n_fixture import RUNTIME_TAG, fixture_runtime_digests


FIXTURE = Path(__file__).resolve().parents[1] / 'fixtures' / 'sugarcube_2373' / 'short_event.html'


class SugarCubeProductTests(unittest.TestCase):
    def wiki_literal_fixture(self):
        first = '[[ B&#111;ard -&gt;Trip Record][$points = 3]]'
        second = '[[Trip Record&lt;-Board]]'
        dynamic = '[[innerWidth|Trip Record]]\n[[Board|$route]]\n[[$label|Trip Record]]'
        script = '&lt;&lt;script&gt;&gt;setup.debug = "[[Scripted|Trip Record]]";&lt;&lt;/script&gt;&gt;'
        broken = '<tw-passagedata pid="3" name="Broken">[[Broken|Trip Record]]&lt;&lt;if $flag&gt;&gt;</tw-passagedata>'
        text = self.original.decode('utf-8').replace(
            'The ferry is ready to leave.', f'Before the crossing.\n{first}\n{second}\n{dynamic}\n{script}\nAfter boarding.',
        ).replace('</tw-storydata>', f'{broken}\n<tw-passagedata pid="4" name="$route">A decoy.</tw-passagedata>\n</tw-storydata>')
        self.original = text.encode('utf-8')
        self.source.write_bytes(self.original)
        self.approve()
        review = json.loads((self.root / 'coverage/sugarcube_wiki_literal_review.json').read_text(encoding='utf-8'))
        groups = {row['display_text']: row['locations'] for row in review['pending_by_display_text']}
        self.assertEqual(review['pending_count'], 3)
        self.assertEqual(set(groups), {'Board', 'innerWidth'})
        selected, unselected = groups['Board']
        self.assertIn(first, selected['nearby_raw_html'])
        self.assertEqual(selected['destination'], 'Trip Record')
        self.assertEqual(selected['passage_name'], 'Canal Crossing')
        location = selected['location']
        self.assertEqual(text[location['start']:location['end']], 'B&#111;ard')
        self.assertEqual(location['link_sha256'], sha256(first.encode()).hexdigest())
        self.assertNotEqual(location, unselected['location'])
        manifest = review['confirmation_template']
        manifest['locations'].append(location)
        manifest_path = self.root / 'translation_context/confirmed_wiki_literals.json'
        self.config['sugarcube']['confirmed_wiki_literals_file'] = 'translation_context/confirmed_wiki_literals.json'
        self.save_config()
        return text, first, manifest_path, manifest

    def test_wiki_literal_confirmation_reaches_sync_batch_preview_and_revoked_apply(self):
        text, first, path, manifest = self.wiki_literal_fixture()
        path.write_text(json.dumps(manifest), encoding='utf-8')
        _, status = self.cli('coverage-status')
        self.assertEqual(status['result']['gate']['review_status'], 'stale', status)
        self.approve()
        review = json.loads((self.root / 'coverage/sugarcube_wiki_literal_review.json').read_text(encoding='utf-8'))
        self.assertEqual(review['confirmation_template'], manifest)
        self.assertEqual(review['pending_count'], 2)
        rows = [json.loads(line) for line in (self.root / 'coverage/coverage_candidates.jsonl').read_text(
            encoding='utf-8',
        ).splitlines()]
        (board,) = [row for row in rows if row['classification'] == 'translatable' and row['raw_excerpt'] == 'Board']
        self.config['sugarcube']['candidate_ids'] = [board['candidate_id']]
        self.save_config()
        package = self.root / 'batch-confirmed'
        _, built = self.cli('sugarcube-batch-build', '--output-dir', str(package))
        self.assertTrue(built['ok'], built)
        batch_manifest = package / 'manifest.json'
        frozen = json.loads(batch_manifest.read_text(encoding='utf-8'))
        self.assertEqual(frozen['parts'][0]['requests'][0]['expected_ids'], [board['candidate_id']])
        self.assertTrue(self.cli('sugarcube-batch-verify', str(batch_manifest))[1]['ok'])
        with mock.patch.object(self.model, 'side_effect', lambda *_a, **_k: {
            'parsed': {'translations': [{'id': board['candidate_id'], 'translation': '登船'}]},
        }):
            _, started = self.cli('sync-start')
        self.assertEqual(started['status'], 'completed', started)
        run = started['result']['run_id']
        preview = self.check(run)
        expected = text.replace(first, '[[ &quot;登船&quot; -&gt;Trip Record][$points = 3]]', 1).encode('utf-8')
        self.assertEqual(preview.read_bytes(), expected)
        snapshot = batch._sugarcube_snapshot()
        path.write_text(json.dumps({**manifest, 'locations': []}), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'wiki_literals.stale'):
            snapshot.sync.adapter.read_live_documents(snapshot.project)
        for flags in ((), ('--force',)):
            _, rejected = self.cli('apply', run, *flags)
            self.assertEqual(rejected['error']['code'], 'STALE_CHECK', rejected)
            self.assertFalse(self.output.exists())
        self.assertFalse(self.cli('sugarcube-batch-verify', str(batch_manifest))[1]['ok'])
        # Coverage remains available even with a revoked ID in the trial scope.
        self.approve()
        del self.config['sugarcube']['candidate_ids']
        self.save_config()
        self.assertFalse(self.cli('apply', run, '--force')[1]['ok'])
        self.assertFalse(self.cli('sugarcube-batch-verify', str(batch_manifest))[1]['ok'])
        self.assertFalse(self.output.exists())
        path.write_text(json.dumps(manifest), encoding='utf-8')
        self.config['sugarcube']['candidate_ids'] = [board['candidate_id']]
        self.save_config()
        self.approve()
        self.assertEqual(self.check(run).read_bytes(), expected)
        self.assertTrue(self.cli('apply', run)[1]['ok'])
        self.assertEqual(self.output.read_bytes(), expected)
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_wiki_literal_confirmation_rejects_invalid_or_ineligible_records(self):
        text, _, path, manifest = self.wiki_literal_fixture()
        (valid,) = manifest['locations']
        invalid = [
            ({**manifest, 'schema_version': True}, 'invalid_manifest'),
            ({**manifest, 'source_sha256': 'f' * 64}, 'source_sha256_mismatch'),
            ({**manifest, 'locations': [valid, valid]}, 'duplicate_or_conflicting_location'),
            ({**manifest, 'locations': [valid, {**valid, 'raw_label': 'Board'}]}, 'duplicate_or_conflicting_location'),
        ]
        for key, value in (('raw_label', 'Board'), ('link_sha256', 'f' * 64), ('passage_id', '2'),
                           ('start', valid['start'] + 1)):
            invalid.append(({**manifest, 'locations': [{**valid, key: value}]}, 'ineligible_location'))
        for link, label, pid in (
            ('[[Board|$route]]', 'Board', '1'), ('[[$label|Trip Record]]', '$label', '1'),
            ('[[Scripted|Trip Record]]', 'Scripted', '1'), ('[[Broken|Trip Record]]', 'Broken', '3'),
        ):
            start = text.index(link) + 2
            claim = {'passage_id': pid, 'start': start, 'end': start + len(label), 'raw_label': label,
                     'link_sha256': sha256(link.encode()).hexdigest()}
            invalid.append(({**manifest, 'locations': [valid, claim]}, 'ineligible_location'))
        for payload, reason in invalid:
            with self.subTest(payload=payload):
                path.write_text(json.dumps(payload), encoding='utf-8')
                code, rejected = self.cli('coverage-status')
                self.assertNotEqual(code, 0)
                self.assertIn(reason, rejected['error']['message'])
        path.write_text(json.dumps(manifest), encoding='utf-8')
        self.source.write_bytes(self.original.replace(b'$points = 3', b'$points = 4'))
        self.assertIn('source_sha256_mismatch', self.cli('coverage-status')[1]['error']['message'])
        updated = {**manifest, 'source_sha256': sha256(self.source.read_bytes()).hexdigest()}
        path.write_text(json.dumps(updated), encoding='utf-8')
        self.assertIn('ineligible_location', self.cli('coverage-status')[1]['error']['message'])
        path.write_text('{"schema_version": 1, "schema_version": 1}', encoding='utf-8')
        self.assertIn('duplicate JSON key', self.cli('coverage-status')[1]['error']['message'])
        path.unlink()
        self.assertIn('invalid_manifest', self.cli('coverage-status')[1]['error']['message'])
        self.model.assert_not_called()

    def test_coverage_export_does_not_replace_a_configured_wiki_confirmation(self):
        _, _, _, manifest = self.wiki_literal_fixture()
        manifest_path = self.root / 'coverage/coverage_report.json'
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        self.config['sugarcube']['confirmed_wiki_literals_file'] = str(manifest_path)
        self.save_config()
        _, rejected = self.cli('coverage-status', '--export-dir', str(manifest_path.parent))
        self.assertIn('separate', rejected['error']['message'])
        self.assertEqual(json.loads(manifest_path.read_text(encoding='utf-8')), manifest)
        self.config['sugarcube']['confirmed_wiki_literals_file'] = 'translation_context/coverage_review.json'
        self.save_config()
        self.assertIn('separate', self.cli('coverage-status')[1]['error']['message'])

    def test_cli_glossary_overwrite_previews_and_updates_only_the_exact_variant(self):
        glossary_path = self.root / 'glossary.json'
        candidates = self.root / 'candidates.jsonl'
        rows = [
            {'source': 'credits', 'suggested_target': '点数', 'decision': 'translate'},
            {'source': 'New Term', 'suggested_target': '新词', 'decision': 'translate'},
        ]
        candidates.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        args = ('merge-keywords-to-glossary', str(candidates), '--yes', '--overwrite')
        for overrides in ({}, {'Credits': True, 'credits': False}):
            with self.subTest(overrides=overrides):
                data = {'normalize_map': {'Credits': '鸣谢', 'credits': '积分'}}
                if overrides:
                    data['case_sensitive'] = overrides
                before = json.dumps(data, ensure_ascii=False)
                glossary_path.write_text(before, encoding='utf-8')
                preview = StringIO()
                with redirect_stdout(preview), redirect_stderr(StringIO()):
                    self.assertEqual(batch.main([*args, '--dry-run']), 0)
                self.assertIn('credits "积分" -> "点数"', preview.getvalue())
                self.assertEqual(glossary_path.read_text(encoding='utf-8'), before)
                _, merged = self.cli(*args)
                self.assertTrue(merged['ok'], merged)
                saved = json.loads(glossary_path.read_text(encoding='utf-8'))
                self.assertEqual(saved['normalize_map'], {'Credits': '鸣谢', 'credits': '点数', 'New Term': '新词'})
                self.assertEqual(saved.get('case_sensitive'), overrides or None)
        self.model.assert_not_called()

    def test_cli_merge_can_add_a_variant_of_an_explicit_case_sensitive_entry(self):
        glossary_path = self.root / 'glossary.json'
        glossary = {'normalize_map': {'Credits': '鸣谢'}, 'case_sensitive': {'Credits': True}}
        glossary_path.write_text(json.dumps(glossary), encoding='utf-8')
        candidates = self.root / 'candidates.jsonl'
        candidates.write_text(json.dumps({
            'source': 'credits', 'suggested_target': '积分', 'decision': 'translate',
        }) + '\n', encoding='utf-8')
        _, merged = self.cli('merge-keywords-to-glossary', str(candidates), '--yes', '--overwrite')
        self.assertTrue(merged['ok'], merged)
        saved = json.loads(glossary_path.read_text(encoding='utf-8'))
        self.assertEqual(saved['normalize_map'], {'Credits': '鸣谢', 'credits': '积分'})
        self.assertEqual(saved['case_sensitive'], {'Credits': True})
        self.model.assert_not_called()

    def test_cli_merge_keeps_default_case_sensitive_entries_in_both_modes(self):
        glossary_path = self.root / 'glossary.json'
        before = {'preserve_terms': ['US'], 'non_translatable_exact': ['Badge']}
        new_terms = {'us': '我们', 'badge': '徽章'}
        candidates = self.root / 'candidates.jsonl'
        candidates.write_text(''.join(json.dumps({
            'source': key, 'suggested_target': target, 'decision': 'translate',
        }) + '\n' for key, target in new_terms.items()), encoding='utf-8')
        for options in ((), ('--overwrite',)):
            with self.subTest(options=options):
                glossary_path.write_text(json.dumps(before), encoding='utf-8')
                _, merged = self.cli('merge-keywords-to-glossary', str(candidates), '--yes', *options)
                self.assertTrue(merged['ok'], merged)
                self.assertEqual(merged['result']['accepted'], 2)
                self.assertEqual(merged['result']['overwritten'], 0)
                self.assertEqual(json.loads(glossary_path.read_text(encoding='utf-8')),
                                 {**before, 'normalize_map': new_terms})
        self.model.assert_not_called()

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        self.source = self.root / 'source.html'
        self.output = self.root / 'build' / 'zh.html'
        self.original = FIXTURE.read_bytes()
        self.source.write_bytes(self.original)
        self.config_file = self.root / 'translator_config.json'
        self.config = {
            'engine': 'sugarcube', 'game_root': str(self.root),
            'sugarcube': {'source_html': 'source.html', 'output_html': 'build/zh.html'},
            'prepare': {'enabled': False},
        }
        self.save_config()
        saved = runtime.snapshot_runtime_config()
        stack.callback(runtime.apply_runtime_config, saved)
        # The CLI projects explicit routes into these Batch globals as well.
        for name in ('BATCH_MODEL', 'SYNC_BACKEND', 'SYNC_MODEL', 'PROJECT_ANALYSIS_MODEL', 'FINAL_REVIEW_MODEL'):
            stack.enter_context(mock.patch.object(batch, name, getattr(batch, name)))
        stack.enter_context(mock.patch.object(runtime, 'TRANSLATOR_CONFIG', str(self.config_file)))
        stack.enter_context(mock.patch.object(runtime, 'load_config'))
        stack.enter_context(mock.patch.object(runtime, '_require_gemini_api_key'))
        stack.enter_context(mock.patch('providers.model_capability_probe.default_credential_loader',
                                       return_value='mock-credential'))
        stack.enter_context(mock.patch.object(runtime, 'LOG_DIR', str(self.root / 'logs')))
        stack.enter_context(mock.patch.object(runtime, 'PROGRESS_LOG', str(self.root / 'logs/progress.json')))
        self.model = stack.enter_context(mock.patch('execution.sync_request.run_sync_request',
                                                    side_effect=self.respond))

    def glossary(self, **terms):
        (self.root / 'glossary.json').write_text(
            json.dumps({'normalize_map': terms}, ensure_ascii=False), encoding='utf-8',
        )

    def test_offline_keyword_screen_and_explicit_review(self):
        sample = self.original.replace(
            b'The ferry is ready to leave.',
            b'I met Juniper by the Azure Gate beside $SecretToken.\nPerhaps the Silver House is nearby.\n'
            b'Continue.\nI said I\'m ready.\nThe Silver House has two doors.\nWe called Dr. Vale.\n'
            b'He said P-please and I-I am ready. We found Helio-Port.',
        ).replace(
            b'The log is updated.',
            b'Juniper crossed the Azure Gate beside $SecretToken.\nI trust Juniper.\nPerhaps it will rain again.\n'
            b'Continue.\nNow I\'m ready again.\nThey called for Dr. Vale.\n'
            b'She said P-please and I-I am ready. They entered Helio-Port.',
        )
        self.source.write_bytes(sample)
        candidates = self.root / 'terms.jsonl'
        arguments = ('sugarcube-keywords', '--candidates-jsonl', str(candidates))
        with mock.patch.object(batch, 'create_batch_client', side_effect=AssertionError('offline')):
            self.assertFalse(self.cli(*arguments)[1]['ok'])
            self.assertFalse(candidates.exists())
            self.approve()
            _, screened = self.cli(*arguments)
            self.assertEqual(screened['status'], 'screened', screened)
            rows = [json.loads(line) for line in candidates.read_text(encoding='utf-8').splitlines()]
            self.assertEqual([row['source'] for row in rows], ['Juniper', 'Azure Gate', 'Dr. Vale', 'Helio-Port'])
            for row in rows:
                self.assertEqual((row['passage_count'], row['decision'], row['suggested_target']), (2, 'pending', ''))
                self.assertEqual(len(row['source_item_ids']), 2)
                self.assertEqual({loc['passage_id'] for loc in row['source_locations']}, {'1', '2'})
                self.assertTrue(all(row['source'] in evidence for evidence in row['evidence_items']))
            self.assertFalse(self.cli(*arguments)[1]['ok'])
            self.glossary(existing='已有')
            glossary_path = self.root / 'glossary.json'
            before = glossary_path.read_bytes()
            _, pending = self.cli('merge-keywords-to-glossary', str(candidates), '--yes')
            self.assertTrue(pending['ok'], pending)
            self.assertEqual(glossary_path.read_bytes(), before)

            self.config['sync'] = {'macro_setting_file': 'sync_style.md'}
            self.config['batch'] = {'macro_setting_file': 'unused.md'}
            self.save_config()
            (self.root / 'sync_style.md').write_text('Preserve Azure Gate in English.', encoding='utf-8')
            (self.root / 'unused.md').write_text('Translate Juniper into Chinese.', encoding='utf-8')
            rows[0]['decision'] = 'preserve'
            rows[1].update(decision='translate', suggested_target='天青门')
            rows.append({'source': 'Pending Name', 'suggested_target': ''})
            rows.append({'source': 'Skipped Name', 'suggested_target': '跳过', 'decision': 'skip'})
            candidates.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
            _, preview = self.cli('merge-keywords-to-glossary', str(candidates), '--yes', '--dry-run')
            self.assertTrue(preview['ok'], preview)
            self.assertIn('macro_setting 可能要求保留英文', json.dumps(preview, ensure_ascii=False))
            self.assertNotIn('macro_setting 可能要求翻译', json.dumps(preview, ensure_ascii=False))
            self.assertEqual(glossary_path.read_bytes(), before)
            _, merged = self.cli('merge-keywords-to-glossary', str(candidates), '--yes')
            self.assertTrue(merged['ok'], merged)
        glossary = json.loads(glossary_path.read_text(encoding='utf-8'))
        self.assertEqual(glossary['preserve_terms'], ['Juniper'])
        self.assertEqual(glossary['normalize_map'], {'existing': '已有', 'Azure Gate': '天青门'})
        self.assertEqual(len(list(self.root.glob('glossary.json.bak*'))), 1)
        self.assertEqual(self.source.read_bytes(), sample)
        self.model.assert_not_called()

    def test_offline_keyword_jsonl_matches_baseline(self):
        sample = self.original.replace(b'\r\n', b'\n').replace(
            b'The ferry is ready to leave.',
            b'We met Juniper by the Azure Gate with $GhostToken.\nWe called Dr. Vale.\nContinue.',
        ).replace(
            b'The log is updated.',
            b'Juniper crossed the Azure Gate. We trust Juniper.\nThey called Dr. Vale with $GhostToken.',
        ).replace(
            b'</tw-storydata>',
            b'<tw-passagedata pid="3" name="Landing" tags="">\n'
            b'After the lights had all gone out and the rails had turned cold, we found Juniper and the Azure Gate. '
            b'They decided to check the weather and wait for daylight before leaving on the next ferry.\n'
            b'</tw-passagedata>\n'
            b'<tw-passagedata pid="4" name="Depot" tags="">\n'
            b'We waited for Juniper.\nContinue.\n'
            b'</tw-passagedata>\n</tw-storydata>',
        )
        self.source.write_bytes(sample)
        self.approve()
        candidates = self.root / 'terms.jsonl'
        _, screened = self.cli('sugarcube-keywords', '--candidates-jsonl', str(candidates))
        self.assertEqual(screened['status'], 'screened', screened)
        baseline = FIXTURE.with_name('offline_keyword_candidates.jsonl')
        self.assertEqual(candidates.read_bytes(), baseline.read_text(encoding='utf-8').encode('utf-8'))
        self.model.assert_not_called()

    def test_macro_draft_preview_and_confirmed_publication(self):
        self.source.write_bytes(self.original.replace(
            b'The ferry is ready to leave.',
            b'Mira: Keep your voice down. Azure Gate is a myth.\nAzure Gate is the eastern entrance.\n'
            b'It is a lovely evening. Overhead is a chain of lights. Mira is the first to appear.',
        ))
        self.glossary(Mira='米拉', **{'Azure Gate': '天青门', 'Absent Person': '未出现'})
        self.config['sync'] = {'macro_setting_file': 'context/setting.md'}
        self.config['batch'] = {'macro_setting_file': 'batch_setting.md'}
        self.save_config()
        published = self.root / 'context/setting.md'
        published.parent.mkdir()
        old = b'\xef\xbb\xbf# Old setting\r\n'
        published.write_bytes(old)
        self.assertFalse(self.cli('sugarcube-macro-draft')[1]['ok'])
        self.approve()

        with mock.patch.object(runtime, 'load_config', side_effect=AssertionError('offline')), \
                mock.patch.object(batch, 'create_batch_client', side_effect=AssertionError('offline')):
            self.assertFalse(self.cli('sugarcube-macro-draft', '--passage', 'unreviewed')[1]['ok'])
            _, drafted = self.cli('sugarcube-macro-draft', '--passage', 'Canal Crossing')
            self.assertEqual(drafted['status'], 'drafted', drafted)
            draft = Path(drafted['result']['draft_path'])
            self.assertEqual(drafted['result']['evidence_counts'], {'terms': 2, 'tone': 1, 'world': 1})
            self.assertEqual(drafted['result']['sampled_passages'], [
                {'passage_id': '1', 'passage_name': 'Canal Crossing'},
            ])
            text = draft.read_text(encoding='utf-8')
            self.assertIn('Mira → 米拉', text)
            self.assertIn('Mira: Keep your voice down.', text)
            self.assertIn('Azure Gate is the eastern entrance.', text)
            self.assertNotIn('Absent Person', text)
            self.assertNotIn('lovely evening', text)
            self.assertNotIn('Overhead is', text)
            self.assertNotIn('first to appear', text)
            self.assertNotIn('is a myth', text.split('## 世界观')[1])
            self.assertFalse(self.cli('sugarcube-macro-draft')[1]['ok'])
            self.assertEqual(draft.read_text(encoding='utf-8'), text)

            draft.write_text(text + 'X' * 514, encoding='utf-8')
            preview = self.cli('sugarcube-macro-preview')[1]['result']
            self.assertEqual(preview['status'], 'over_budget')
            units = preview['budget']
            self.assertEqual(units['over_budget_units'], units['required_units_per_request'] - 512)
            _, rejected = self.cli('sugarcube-macro-publish', '--review-sha256', preview['review_sha256'])
            self.assertFalse(rejected['ok'], rejected)
            self.assertIn(f"over by {units['over_budget_units']} units", rejected['error']['message'])
            self.assertEqual(published.read_bytes(), old)

            draft.write_text(text + '- Mira speaks quietly.\n', encoding='utf-8')
            preview = self.cli('sugarcube-macro-preview')[1]['result']
            self.assertTrue(preview['can_publish'], preview)
            self.assertIn('-# Old setting', preview['diff'])
            self.assertIn('+- Mira speaks quietly.', preview['diff'])
            published.write_text('Concurrent edit\n', encoding='utf-8')
            _, stale = self.cli('sugarcube-macro-publish', '--review-sha256', preview['review_sha256'])
            self.assertFalse(stale['ok'], stale)
            self.assertIn('changed', stale['error']['message'])
            self.assertFalse(list(published.parent.glob('setting.md.bak-*')))
            published.write_bytes(old)
            _, applied = self.cli('sugarcube-macro-publish', '--review-sha256', preview['review_sha256'])
            self.assertEqual(applied['status'], 'published', applied)
            self.assertEqual(Path(applied['result']['backup_path']).read_bytes(), old)
            self.assertEqual(published.read_text(encoding='utf-8'), draft.read_text(encoding='utf-8'))
            self.assertFalse((self.root / 'batch_setting.md').exists())

        _, translation = self.cli('translate-preflight', '--strategy', 'sync')
        macro = translation['result']['macro_setting']
        self.assertEqual(macro['status'], 'included')
        self.assertEqual({key: macro[key] for key in preview['budget']}, preview['budget'])
        self.model.assert_not_called()

    def test_macro_paths_are_project_bound(self):
        self.config['sync'] = {'macro_setting_file': '../external.md'}
        self.save_config()
        self.assertIn('outside the project', self.cli('sugarcube-macro-preview')[1]['error']['message'])
        self.config['sync']['macro_setting_file'] = 'source.html'
        self.save_config()
        self.assertIn('dedicated', self.cli('sugarcube-macro-preview')[1]['error']['message'])
        self.config['sync']['macro_setting_file'] = 'macro_setting.md'
        self.save_config()
        self.assertIn('outside the project', self.cli('sugarcube-macro-draft', '--draft', '../draft.md')[1]['error']['message'])
        self.assertEqual(self.source.read_bytes(), self.original)
        self.model.assert_not_called()

    def test_batch_dispatch_requires_the_sugarcube_engine_and_explicit_batch_kind(self):
        from engine_adapters.project_config import SUGARCUBE_BATCH_MANIFEST_KIND, engine_supports_operation

        manifest = self.root / 'manifest.json'
        manifest.write_text(json.dumps({'kind': 'translation'}), encoding='utf-8')
        for command in ('submit', 'status', 'sugarcube-batch-collect'):
            with self.subTest(command=command):
                self.assertTrue(engine_supports_operation('sugarcube', command))
                self.assertTrue(engine_supports_operation('sugarcube', command, manifest_kind=SUGARCUBE_BATCH_MANIFEST_KIND))
                self.assertFalse(engine_supports_operation('sugarcube', command, manifest_kind='translation'))
                rejected = self.cli(command, str(manifest))[1]
                self.assertEqual(rejected['error']['code'], 'ENGINE_ROUTE_UNSUPPORTED', rejected)
                self.assertIn('explicit SugarCube Batch manifest', rejected['error']['message'])
        self.assertFalse(engine_supports_operation('sugarcube', 'apply', manifest_kind='translation'))
        self.assertTrue(engine_supports_operation('sugarcube', 'apply', manifest_kind=''))

        manifest.write_text(json.dumps({'kind': SUGARCUBE_BATCH_MANIFEST_KIND}), encoding='utf-8')
        with mock.patch.object(batch, '_run_sugarcube_batch_remote', return_value={
            'sugarcube_batch_parent': True, 'status': 'selected',
        }) as remote:
            selected = self.cli('status', str(self.root), '--local')[1]
            self.assertEqual(selected['status'], 'selected', selected)
            self.assertEqual(remote.call_args.args[1], manifest.resolve())
            remote.reset_mock()
            self.config['engine'] = 'renpy'
            self.save_config()
            for command in ('status', 'check', 'apply'):
                rejected = self.cli(command, str(manifest))[1]
                self.assertEqual(rejected['error']['code'], 'ENGINE_ROUTE_UNSUPPORTED', rejected)
                self.assertIn('owns this Batch manifest', rejected['error']['message'])
            missing = self.cli('sugarcube-batch-collect')[1]
            self.assertEqual(missing['error']['code'], 'ENGINE_ROUTE_UNSUPPORTED', missing)
            self.assertIn('Select a SugarCube project', missing['error']['message'])
            remote.assert_not_called()
        self.model.assert_not_called()

    def test_offline_batch_build_matches_frozen_sync_and_rejects_stale_packages(self):
        from execution.sugarcube_sync import SugarCubeSync

        self.approve()
        self.glossary(ferry='渡船')
        self.macro('Keep the narrative voice dry.')
        self.config['sugarcube'].update(request_grouping='scene', batch_max_requests=1)
        self.config['model_routing'] = {
            'schema_version': 1,
            'providers': {'gemini': {
                'label': 'Gemini', 'adapter': 'gemini', 'provider': 'gemini',
                'credential_ref': {'kind': 'api_keys_json', 'name': 'api_keys'},
            }},
            'profiles': {'same': {'label': 'Gemini', 'provider_id': 'gemini', 'model': 'gemini-3.1-flash-lite'}},
            'defaults': {'primary_profile_id': 'same', 'execution_strategy': 'sync'},
            'legacy_entrypoints': {'sync_profile_id': 'same', 'batch_profile_id': 'same'},
            'routes': {},
        }
        self.save_config()
        plans = []
        real = SugarCubeSync.build_plan

        def capture(service, **kwargs):
            plan = real(service, **kwargs)
            plans.append(plan)
            return plan

        out = self.root / 'batch-offline'
        with (
            mock.patch.object(SugarCubeSync, 'build_plan', capture),
            mock.patch.object(batch, 'create_batch_client', side_effect=AssertionError('offline')),
        ):
            _, sync = self.cli('translate-preflight', '--strategy', 'sync')
            _, preview = self.cli('translate-preflight', '--strategy', 'gemini_batch')
            _, built = self.cli('sugarcube-batch-build', '--output-dir', str(out))
        self.assertEqual(preview['status'], 'ready', preview)
        self.assertEqual(built['status'], 'built', built)
        self.assertEqual(sync['result']['priority_context'], preview['result']['priority_context'])
        self.assertEqual(preview['result']['offline_batch']['part_count'], 2)
        self.assertEqual(preview['result']['offline_batch']['parts'], built['result']['parts'])
        manifest_path = out / 'manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        for i, part in enumerate(manifest['parts']):
            frozen = plans[0].requests[i]
            row = json.loads((out / part['file']).read_text(encoding='utf-8'))
            request = row['request']
            self.assertEqual(request['contents'][0]['parts'][0]['text'], frozen.user_prompt)
            self.assertEqual(request['systemInstruction']['parts'][0]['text'], frozen.system_instruction)
            self.assertEqual(request['generationConfig']['responseJsonSchema'], frozen.response_schema)
            self.assertEqual(request['generationConfig']['maxOutputTokens'],
                             frozen.generation_config['max_output_tokens'])
            self.assertEqual(part['requests'], [{'key': row['key'], 'expected_ids': frozen.expected_ids}])
        self.assertEqual(manifest['coverage_review'], 'confirmed')
        self.assertTrue(all(manifest['context_fingerprints'].values()))
        _, verified = self.cli('sugarcube-batch-verify', str(manifest_path))
        self.assertEqual(verified['status'], 'verified', verified)
        part_path = out / manifest['parts'][0]['file']
        original_part = part_path.read_bytes()
        part_path.write_bytes(original_part + b'\n')
        _, corrupt = self.cli('sugarcube-batch-verify', str(manifest_path))
        self.assertIn('rebuild', corrupt['error']['message'])
        part_path.write_bytes(original_part)
        self.config['sugarcube']['candidate_ids'] = manifest['parts'][0]['requests'][0]['expected_ids'][:1]
        self.save_config()
        _, stale_scope = self.cli('sugarcube-batch-verify', str(manifest_path))
        self.assertIn('scope changed', stale_scope['error']['message'])
        del self.config['sugarcube']['candidate_ids']
        self.save_config()
        self.source.write_bytes(self.original + b'\n')
        _, stale_html = self.cli('sugarcube-batch-verify', str(manifest_path))
        self.assertIn('rebuild', stale_html['error']['message'])
        self.model.assert_not_called()

    def macro(self, content):
        (self.root / 'macro_setting.md').write_text(content, encoding='utf-8')

    def build_fake_batch(self, *, max_requests=1):
        self.approve()
        self.config['sugarcube'].update(request_grouping='scene', batch_max_requests=max_requests)
        self.save_config()
        package = self.root / 'batch-package'
        _, built = self.cli('sugarcube-batch-build', '--output-dir', str(package))
        self.assertTrue(built['ok'], built)
        return package

    def test_frozen_v1_batch_still_verifies_and_imports_without_rewriting_requests(self):
        from quality_review.translation_plan import canonical_json

        with (
            mock.patch('execution.sugarcube_sync._PROMPT_VERSION', 1),
            mock.patch('execution.sugarcube_sync._request_prompt', side_effect=canonical_json),
        ):
            package = self.build_fake_batch(max_requests=10)
        target = str(package / 'manifest.json')
        part_file = package / 'part-0001.jsonl'
        original_requests = part_file.read_bytes()
        first_row = json.loads(original_requests.splitlines()[0])
        legacy_prompt = json.loads(first_row['request']['contents'][0]['parts'][0]['text'])
        self.assertIn('texts', legacy_prompt)
        self.assertNotIn('targets', legacy_prompt)
        _, verified = self.cli('sugarcube-batch-verify', target)
        self.assertEqual(verified['status'], 'verified', verified)
        remote = FakeGeminiBatch()
        with mock.patch.object(batch, 'create_batch_client', return_value=remote):
            _, sent = self.cli('submit', target, '--part', '1')
            remote.complete(sent['result']['parts'][0]['job_name'])
            _, imported = self.cli('download', target, '--part', '1')
            self.assertEqual(imported['status'], 'complete', imported)
        preview = self.check(target)
        self.assertEqual(self.cli('apply', target)[1]['status'], 'applied')
        self.assertEqual(self.output.read_bytes(), preview.read_bytes())
        self.assertEqual(part_file.read_bytes(), original_requests)
        self.model.assert_not_called()

    def test_batch_receipt_loss_and_checked_parent_output(self):
        package = self.build_fake_batch()
        target = str(package / 'manifest.json')
        remote = FakeGeminiBatch()
        remote.lose_receipt = True
        with mock.patch.object(batch, 'create_batch_client', return_value=remote) as client:
            _, local = self.cli('status', target, '--local')
            self.assertEqual(local['result']['valid_items'], 0)
            client.assert_not_called()
            _, lost = self.cli('submit', target, '--part', '1')
            self.assertIn('recover-submit', lost['error']['message'])
            _, blocked = self.cli('submit', target, '--part', '1', '--resume')
            self.assertIn('uncertain', blocked['error']['message'])
            remote.hide_jobs = True
            _, missing = self.cli('recover-submit', target, '--part', '1')
            self.assertIn('no unique', missing['error']['message'])
            remote.hide_jobs = False
            _, recovered = self.cli('recover-submit', target, '--part', '1')
            self.assertEqual(recovered['result']['parts'][0]['job_name'], 'batches/job-1')
            self.assertEqual(remote.create_calls, 1)
            self.assertEqual(next(iter(remote.inputs.values())), (package / 'part-0001.jsonl').read_bytes())
            _, busy = self.cli('submit', target, '--part', '2')
            self.assertIn('Another part is active', busy['error']['message'])
            _, incomplete = self.cli('check', target)
            self.assertEqual(incomplete['result']['check']['writeback_gate']['decision'], 'deny')
            raw = remote.complete('batches/job-1')
            _, polled = self.cli('status', target, '--part', '1')
            self.assertEqual(polled['result']['parts'][0]['job_state'], 'JOB_STATE_SUCCEEDED')
            from execution.sugarcube_batch_remote import RemoteBatch

            save = RemoteBatch._save

            def lose_download_commit(state):
                if state.get('result_jsonl_sha256'):
                    raise OSError('fake crash after raw download checkpoint')
                save(state)

            with mock.patch.object(RemoteBatch, '_save', staticmethod(lose_download_commit)):
                self.assertFalse(self.cli('download', target, '--part', '1')[1]['ok'])
            _, imported = self.cli('download', target, '--part', '1')
            self.assertGreater(imported['result']['valid_items'], 0)
            _, again = self.cli('download', target, '--part', '1')
            self.assertEqual(imported, again)
            self.assertEqual(remote.download_calls, 1)
            self.assertEqual((package / 'batch-state/part-0001/results.jsonl').read_bytes(), raw)
            pending = json.loads((package / 'manifest.json').read_bytes())['parts'][1]['requests'][0]['expected_ids'][0]
            _, query = self.cli('sugarcube-query', target, '--candidate-id', pending)
            self.assertEqual(query['result']['matches'], [])
            _, rejected = self.cli('sugarcube-revise', target, '--candidate-id', pending, '--translated-text', '译文')
            self.assertIn('no stored translation', rejected['error']['message'])
            from providers.model_usage_ledger import query_usage

            usage = query_usage(str(self.root))
            self.assertEqual(usage['totals']['total_tokens'], 42)
            self.source.write_bytes(self.original + b'\n')
            _, stale = self.cli('submit', target, '--part', '2')
            self.assertFalse(stale['ok'])
            self.assertEqual(remote.create_calls, 1)
            self.source.write_bytes(self.original)
            self.assertTrue(self.cli('submit', target, '--part', '2')[1]['ok'])
            remote.complete('batches/job-2')
            _, full = self.cli('download', target, '--part', '2')
            self.assertEqual(full['result']['unresolved_items'], 0)
        _, checked = self.cli('check', target)
        self.assertEqual(checked['result']['check']['writeback_gate']['decision'], 'allow', checked)
        preview = Path(checked['artifacts']['preview_html'])
        self.assertFalse(self.output.exists())
        self.source.write_bytes(self.original + b'\n')
        _, changed = self.cli('apply', target, '--force')
        self.assertFalse(changed['ok'])
        self.assertFalse(self.output.exists())
        self.source.write_bytes(self.original)
        preview_bytes = preview.read_bytes()
        preview.write_bytes(preview_bytes + b'\n')
        self.assertFalse(self.cli('apply', target, '--force')[1]['ok'])
        preview.write_bytes(preview_bytes)
        raw_path = package / 'batch-state/part-0001/results.jsonl'
        raw_path.write_bytes(raw + b'\n')
        self.assertFalse(self.cli('apply', target, '--force')[1]['ok'])
        raw_path.write_bytes(raw)
        self.assert_rejected_patches_preserve_checked_results(target, checked)
        _, applied = self.cli('apply', target)
        self.assertEqual(applied['status'], 'applied', applied)
        self.assertEqual(self.output.read_bytes(), preview_bytes)
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertEqual(self.cli('apply', target)[1]['status'], 'already_applied')
        _, queried = self.cli('sugarcube-query', target, '--source-contains', 'The ferry is ready')
        (row,) = queried['result']['matches']
        _, revised = self.cli('sugarcube-revise', target, '--candidate-id', row['candidate_id'],
                              '--translated-text', '渡船即将启航。')
        self.assertEqual(revised['status'], 'revised', revised)
        self.assertEqual(self.cli('apply', target, '--force')[1]['error']['code'], 'STALE_CHECK')
        original_output = self.output
        self.output = self.root / 'build' / 'revised.html'
        self.config['sugarcube']['output_html'] = str(self.output)
        self.save_config()
        revised_preview = self.check(target)
        self.assertEqual(self.cli('apply', target)[1]['status'], 'applied')
        self.assertEqual(self.output.read_bytes(), revised_preview.read_bytes())
        self.assertIn('渡船即将启航。'.encode(), self.output.read_bytes())
        self.assertEqual(original_output.read_bytes(), preview_bytes)
        self.assertEqual((package / 'batch-state/part-0001/results.jsonl').read_bytes(), raw)
        self.model.assert_not_called()

    def test_batch_recover_submit_uses_journal_without_provider(self):
        from execution.sugarcube_batch_remote import RemoteBatch

        target = str(self.build_fake_batch() / 'manifest.json')
        remote = FakeGeminiBatch()
        save = RemoteBatch._save

        def lose_local_commit(state):
            if state.get('job_name'):
                raise OSError('fake crash before local job receipt commit')
            save(state)

        with (
            mock.patch.object(batch, 'create_batch_client', return_value=remote),
            mock.patch.object(RemoteBatch, '_save', staticmethod(lose_local_commit)),
        ):
            self.assertFalse(self.cli('submit', target, '--part', '1')[1]['ok'])
        with mock.patch.object(batch, 'create_batch_client', side_effect=AssertionError('offline recovery')):
            _, recovered = self.cli('recover-submit', target, '--part', '1', '--no-verify')
        self.assertEqual(recovered['result']['parts'][0]['job_name'], 'batches/job-1')
        self.assertEqual(remote.create_calls, 1)

    def test_batch_resumes_saved_upload_after_definitive_rejection(self):
        from google.genai.errors import ClientError

        target = str(self.build_fake_batch() / 'manifest.json')
        remote = FakeGeminiBatch()
        create = remote.batches.create
        remote.batches.create = mock.Mock(side_effect=[ClientError(429, {'message': 'fake queue quota'})])
        with mock.patch.object(batch, 'create_batch_client', return_value=remote):
            _, rejected = self.cli('submit', target, '--part', '1')
            self.assertIn('HTTP 429', rejected['error']['message'])
            _, local = self.cli('status', target, '--local')
            self.assertTrue(local['result']['parts'][0]['upload_saved'])
            self.assertFalse(local['result']['parts'][0]['recovery_required'])
            self.assertFalse(self.cli('submit', target, '--part', '1')[1]['ok'])
            remote.batches.create = create
            _, resumed = self.cli('submit', target, '--part', '1', '--resume')
        self.assertEqual(resumed['result']['parts'][0]['job_name'], 'batches/job-1')
        self.assertEqual(len(remote.inputs), 1)

    def test_batch_remote_success_with_failed_missing_or_foreign_rows(self):
        package = self.build_fake_batch(max_requests=10)
        remote = FakeGeminiBatch()
        for label, transform, expected_reasons in (
            ('valid and failed', lambda rows: [rows[0], {'key': rows[1]['key'], 'status': {'code': 13}}],
             ['remote_request_failed']),
            ('missing and foreign', lambda rows: [{'key': rows[0]['key'], 'response': {'text': json.dumps({
                'translations': [{'id': 'read-only-foreign-id', 'translation': '越权译文'}]})}}],
             ['unexpected_or_duplicate_target_id', 'missing_request_key']),
            ('duplicated request', lambda rows: [rows[0], rows[0], rows[1]], ['duplicate_request_key']),
        ):
            with self.subTest(label=label), mock.patch.object(batch, 'create_batch_client', return_value=remote):
                # A separate valid package per fake job avoids changing an imported raw receipt.
                target_dir = package if label == 'valid and failed' else self.root / label
                if target_dir != package:
                    _, built = self.cli('sugarcube-batch-build', '--output-dir', str(target_dir))
                    self.assertTrue(built['ok'], built)
                target = str(target_dir / 'manifest.json')
                _, sent = self.cli('submit', target, '--part', '1')
                job = sent['result']['parts'][0]['job_name']
                remote.complete(job, transform=transform)
                _, result = self.cli('download', target, '--part', '1')
                self.assertEqual(result['status'], 'incomplete', result)
                report_path = result['result']['parts'][0]['unresolved_path']
                report = json.loads(Path(report_path).read_text(encoding='utf-8'))
                self.assertEqual([row['reason'] for row in report['requests']], expected_reasons)
                self.assertEqual(report['accepted_items'] > 0, label != 'missing and foreign')
                self.assertEqual(self.cli('check', target)[1]['result']['check']['writeback_gate']['decision'], 'deny')
                self.assertFalse(self.cli('apply', target, '--force')[1]['ok'])
                self.assertFalse(self.output.exists())
        self.model.assert_not_called()

    def test_batch_gap_retry_then_interrupted_sync_uses_current_context_and_one_parent(self):
        from execution.sync_run_service import SyncRunService
        from providers.model_usage_ledger import query_usage

        package = self.build_fake_batch(max_requests=10)
        parent = str(package / 'manifest.json')
        original_manifest = json.loads(Path(parent).read_text(encoding='utf-8'))
        failed = max(original_manifest['parts'][0]['requests'], key=lambda row: len(row['expected_ids']))
        self.assertGreater(len(failed['expected_ids']), 1)
        rows = [json.loads(line) for line in (package / 'part-0001.jsonl').read_text(encoding='utf-8').splitlines()]
        failed_prompt = json.loads(next(row for row in rows if row['key'] == failed['key'])
                                   ['request']['contents'][0]['parts'][0]['text'])
        sync_tail = failed['expected_ids'][0]
        source = next(row['text'] for row in failed_prompt['targets'] if row['occurrence_id'] == sync_tail)
        term = re.search(r'[A-Za-z]{3,}', source).group()
        remote = FakeGeminiBatch()

        def drop_tail(rows):
            for row in rows:
                part = row['response']['candidates'][0]['content']['parts'][0]
                model = json.loads(part['text'])
                model['translations'] = [item for item in model['translations'] if item['id'] != sync_tail]
                part['text'] = json.dumps(model)
            return rows

        with mock.patch.object(batch, 'create_batch_client', return_value=remote):
            self.assertFalse(self.cli('sugarcube-batch-retry', parent)[1]['ok'])
            self.assertFalse(self.cli('sugarcube-batch-sync', parent)[1]['ok'])
            self.model.assert_not_called()
            _, submitted = self.cli('submit', parent, '--part', '1')
            job = submitted['result']['parts'][0]['job_name']
            remote.complete(job, transform=lambda rows: [
                {'key': row['key'], 'status': {'code': 13}} if row['key'] == failed['key'] else row for row in rows
            ])
            _, collected = self.cli('sugarcube-batch-collect', parent)
            self.assertTrue(collected['result']['collection_complete'])
            self.assertEqual(collected['result']['unresolved_items'], len(failed['expected_ids']))
            from execution.sugarcube_batch_store import BatchResultStore

            store = BatchResultStore(original_manifest, package / 'batch-state', output_lock_dir=self.root / 'locks')
            before = store.list_item_results()
            self.assertTrue(before)
            self.glossary(**{term: '补译指定术语'})
            self.macro('Current Batch retry setting')
            self.source.write_bytes(self.original + b'\n')
            self.assertFalse(self.cli('sugarcube-batch-retry', parent)[1]['ok'])
            self.source.write_bytes(self.original)
            _, built = self.cli('sugarcube-batch-retry', parent)
            self.assertTrue(built['ok'], built)
            retry_path = Path(built['result']['retry_manifest_path'])
            retry_manifest = json.loads(retry_path.read_text(encoding='utf-8'))
            self.assertEqual(retry_manifest['retry_of'], original_manifest['manifest_sha256'])
            actual = {item for part in retry_manifest['parts'] for req in part['requests'] for item in req['expected_ids']}
            self.assertEqual(actual, set(failed['expected_ids']))
            self.assertTrue(self.cli('sugarcube-batch-verify', str(retry_path))[1]['ok'])
            text = (retry_path.parent / 'part-0001.jsonl').read_text(encoding='utf-8')
            self.assertIn('Current Batch retry setting', text)
            self.assertIn('补译指定术语', text)
            self.assertFalse(self.cli('sugarcube-batch-sync', parent)[1]['ok'])
            for index in range(1, len(retry_manifest['parts']) + 1):
                _, sent = self.cli('submit', str(retry_path), '--part', str(index))
                self.assertTrue(sent['ok'], sent)
                remote.complete(sent['result']['parts'][index - 1]['job_name'], transform=drop_tail)
                _, tail = self.cli('sugarcube-batch-collect', parent)
                self.assertTrue(tail['ok'], tail)
            self.assertEqual(tail['result']['unresolved_items'], 1)
            used = query_usage(self.root)['totals']['total_tokens']
            self.assertTrue(self.cli('sugarcube-batch-collect', parent)[1]['ok'])
            self.assertEqual(used, query_usage(self.root)['totals']['total_tokens'])
            self.assertEqual(remote.download_calls, 1 + len(retry_manifest['parts']))

        self.macro('Latest Sync supplement setting')
        self.config['sugarcube'].update(max_in_flight=3, max_elapsed_seconds=1234, max_total_attempts_per_run=7)
        self.save_config()
        self.model.side_effect = lambda payload, *_args, **_kwargs: {
            **self.respond(payload),
            'usage_metadata': {'promptTokenCount': 5, 'candidatesTokenCount': 3, 'totalTokenCount': 8},
        }
        with mock.patch.object(SyncRunService, '_execute', side_effect=OSError('fixture interrupted after bootstrap')):
            self.assertFalse(self.cli('sugarcube-batch-sync', parent)[1]['ok'])
        self.model.assert_not_called()
        _, interrupted = self.cli('status', parent, '--local')
        self.assertTrue(interrupted['result']['sync_in_progress'])
        sync_id = interrupted['result']['sync_run_id']
        self.assertFalse(self.cli('sugarcube-batch-retry', parent)[1]['ok'])
        with mock.patch.object(BatchResultStore, 'record_sync', side_effect=OSError('fixture interrupted before parent import')):
            self.assertFalse(self.cli('sugarcube-batch-sync', parent)[1]['ok'])
        self.model.assert_called_once()
        _, complete = self.cli('sugarcube-batch-sync', parent)
        self.assertTrue(complete['ok'], complete)
        self.assertEqual(complete['result']['unresolved_items'], 0)
        self.assertEqual(complete['result']['sync_run_id'], sync_id)
        self.model.assert_called_once()
        prompt = self.model.call_args.args[0]['contents']
        self.assertEqual(json.loads(prompt)['expected_ids'], [sync_tail])
        self.assertIn('Latest Sync supplement setting', prompt)
        policy = json.loads(SyncRunStore(package / 'batch-state/sync-runs', sync_id).get_run()['policy_json'])
        self.assertEqual((policy['max_in_flight'], policy['max_elapsed_seconds'], policy['max_total_attempts_per_run']),
                         (3, 1234, 7))
        self.assertEqual(query_usage(self.root)['totals']['total_tokens'], used + 8)
        self.assertTrue(self.cli('sugarcube-batch-sync', parent)[1]['ok'])
        self.model.assert_called_once()
        self.assertEqual(query_usage(self.root)['totals']['total_tokens'], used + 8)
        current = {row['item_id']: row for row in store.list_item_results()}
        self.assertEqual(before, [current[row['item_id']] for row in before])
        _, checked = self.cli('check', parent)
        self.assertEqual(checked['result']['check']['writeback_gate']['decision'], 'allow', checked)
        preview = Path(checked['artifacts']['preview_html']).read_bytes()
        self.source.write_bytes(self.original + b'\n')
        self.assertFalse(self.cli('apply', parent, '--force')[1]['ok'])
        self.assertFalse(self.output.exists())
        self.source.write_bytes(self.original)
        self.assertTrue(self.cli('apply', parent)[1]['ok'])
        self.assertEqual(self.output.read_bytes(), preview)
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_batch_collect_cancelled_expired_and_failed_parts_before_repair(self):
        from google.genai.errors import ClientError

        first = self.build_fake_batch()
        for state in ('JOB_STATE_CANCELLED', 'JOB_STATE_EXPIRED', 'JOB_STATE_FAILED'):
            with self.subTest(state=state):
                package = first if state == 'JOB_STATE_CANCELLED' else self.root / state
                if package != first:
                    self.assertTrue(self.cli('sugarcube-batch-build', '--output-dir', str(package))[1]['ok'])
                parent = str(package / 'manifest.json')
                remote = FakeGeminiBatch()
                remote.lose_receipt = True
                with mock.patch.object(batch, 'create_batch_client', return_value=remote):
                    self.assertFalse(self.cli('submit', parent, '--part', '1')[1]['ok'])
                    if state != 'JOB_STATE_FAILED':
                        remote.complete('batches/job-1')
                    remote.jobs['batches/job-1'].state = state
                    if state == 'JOB_STATE_EXPIRED':
                        remote.files.download = mock.Mock(side_effect=ClientError(404, {'message': 'fake expired'}))
                    _, collected = self.cli('sugarcube-batch-collect', parent, '--skip-unsubmitted')
                    self.assertTrue(collected['ok'], collected)
                    self.assertEqual(remote.create_calls, 1)
                    result = collected['result']
                    self.assertTrue(result['collection_complete'])
                    self.assertEqual(result['parts'][0]['job_state'], state)
                    self.assertGreater(result['unresolved_items'], 0)
                    self.assertEqual(bool(result['valid_items']), state == 'JOB_STATE_CANCELLED')
                    report = json.loads(Path(result['parts'][1]['unresolved_path']).read_text(encoding='utf-8'))
                    self.assertEqual(report['requests'][0]['reason'], 'unsubmitted_skipped')
                    self.assertFalse(self.cli('submit', parent, '--part', '2')[1]['ok'])
                    _, retry = self.cli('sugarcube-batch-retry', parent)
                    self.assertTrue(retry['ok'], retry)
                    self.assertEqual(remote.create_calls, 1)
        self.model.assert_not_called()

    def save_config(self):
        self.config_file.write_text(json.dumps(self.config), encoding='utf-8')

    def cli(self, *args):
        output, errors = StringIO(), StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            try:
                code = batch.main([*args, '--output', 'json'])
            except SystemExit as exc:
                code = exc.code
        try:
            return code, json.loads(output.getvalue())
        except json.JSONDecodeError as exc:
            self.fail(f'Expected JSON, got {output.getvalue()} / {errors.getvalue()} ({exc})')

    def approve(self):
        package = self.root / 'coverage'
        _, exported = self.cli('coverage-status', '--export-dir', str(package))
        self.assertEqual(exported['result']['engine'], 'sugarcube', exported)
        self.assertEqual(Path(exported['result']['wiki_literal_review_path']),
                         package / 'sugarcube_wiki_literal_review.json')
        path = package / 'coverage_review_template.json'
        review = json.loads(path.read_text(encoding='utf-8'))
        review.update(status='human_reviewed', reviewer={'type': 'human', 'id': 'fixture'},
                      confirmed_at='2026-01-01T00:00:00Z')
        path.write_text(json.dumps(review), encoding='utf-8')
        _, imported = self.cli('coverage-review-import', '--file', str(path))
        self.assertTrue(imported['ok'], imported)

    @staticmethod
    def respond(payload, *_args, **_kwargs):
        prompt = json.loads(payload['contents'])
        return {'parsed': {'translations': [
            {'id': row['occurrence_id'], 'translation': '译文 ' + row['text']}
            for row in prompt['targets']
        ]}}

    def completed(self):
        self.approve()
        _, started = self.cli('sync-start')
        self.assertEqual(started['status'], 'completed', started)
        return started['result']['run_id']

    def assert_rejected_patches_preserve_checked_results(self, target, checked):
        preview = Path(checked['artifacts']['preview_html'])
        preview_before = preview.read_bytes()
        manifest = Path(checked['artifacts']['manifest'])
        manifest_before = manifest.read_bytes()
        _, queried = self.cli('sugarcube-query', target)
        original = queried['result']['matches']
        first, second = (row['candidate_id'] for row in original[:2])
        valid = json.dumps({'candidate_id': first, 'translated_text': '拟议译文一'})
        patch = self.root / 'edits.json'
        patch_before = f'[{valid}]\n'.encode()
        patch.write_bytes(patch_before)
        aliases = ['edits.json', str(self.root) + os.sep + '.' + os.sep + 'edits.json']
        if os.path.normcase('EDITS.JSON') == 'edits.json':
            aliases.append('EDITS.JSON')
        path_pairs = [('edits.json', alias) for alias in aliases]
        if os.name == 'nt':
            extended = r'\\?' + os.sep + str(patch)
            path_pairs.extend([('edits.json', extended), (extended, 'edits.json')])
        with chdir(self.root):
            for dry_run in ((), ('--dry-run',)):
                for input_path, output_path in path_pairs:
                    with self.subTest(target=target, dry_run=bool(dry_run), patch=input_path, output=output_path):
                        patch.write_bytes(patch_before)
                        code, rejected = self.cli('sugarcube-revise', target, '--patch', input_path,
                                                  *dry_run, '--output-file', output_path)
                        self.assertNotEqual(code, 0)
                        self.assertEqual(rejected['error']['code'], 'OUTPUT_FILE_PATH_CONFLICT', rejected)
                        self.assertFalse(rejected['error']['details']['workflow_started'])
                        self.assertEqual(patch.read_bytes(), patch_before)
        self.assertEqual(self.cli('sugarcube-query', target)[1]['result']['matches'], original)
        self.assertEqual(manifest.read_bytes(), manifest_before)
        self.assertEqual(preview.read_bytes(), preview_before)

        duplicate = (f'{{"candidate_id": {json.dumps(first)}, "candidate_id": {json.dumps(second)}, '
                     '"translated_text": "拟议译文二"}')
        for suffix, contents in (('.json', f'[{valid}, {duplicate}]'), ('.jsonl', f'{valid}\n{duplicate}\n')):
            with self.subTest(target=target, suffix=suffix):
                invalid = patch.with_suffix(suffix)
                invalid.write_text(contents, encoding='utf-8')
                code, rejected = self.cli('sugarcube-revise', target, '--patch', str(invalid))
                self.assertNotEqual(code, 0)
                self.assertIn("Duplicate key 'candidate_id'", rejected['error']['message'])
                if suffix == '.jsonl':
                    self.assertIn('line 2', rejected['error']['message'])
                self.assertEqual(self.cli('sugarcube-query', target)[1]['result']['matches'], original)
                self.assertEqual(manifest.read_bytes(), manifest_before)
                self.assertEqual(preview.read_bytes(), preview_before)

    def test_rejected_patches_preserve_sync_check_and_preview(self):
        run = self.completed()
        self.model.reset_mock()
        _, checked = self.cli('check', run)
        self.assertEqual(checked['result']['check']['writeback_gate']['decision'], 'allow', checked)
        self.assert_rejected_patches_preserve_checked_results(run, checked)
        self.assertEqual(self.cli('apply', run)[1]['status'], 'applied')
        self.model.assert_not_called()

    def test_query_dry_run_and_revert_preserve_the_manual_history(self):
        run = self.completed()
        self.model.reset_mock()
        preview = self.check(run).read_bytes()
        store = SyncRunStore(self.root / 'logs/sync_runs', run)
        winners = store.list_item_results()
        checked = store.get_artifact(kind='sugarcube_check')
        query = ('sugarcube-query', run, '--source-contains', 'ferry')
        _, response = self.cli(*query, '--passage', 'Canal Crossing', '--translation-contains', '译文')
        (original,) = response['result']['matches']
        item = original['candidate_id']
        self.assertEqual(original['passage_id'], '1')
        self.assertEqual(original['revision_source'], 'original')
        self.assertEqual(self.cli(*query, '--passage', '1')[1]['result']['matches'], [original])
        self.assertEqual(self.cli(*query, '--passage', '2')[1]['result']['matches'], [])
        text = StringIO()
        with redirect_stdout(text), redirect_stderr(StringIO()):
            self.assertEqual(batch.main(['sugarcube-query', run, '--candidate-id', item]), 0)
        self.assertIn(f'[Canal Crossing] {item} (original)', text.getvalue())

        revise = ('sugarcube-revise', run, '--candidate-id', item, '--translated-text', '渡船准备出发。')
        _, dry = self.cli(*revise, '--dry-run', '--reason', 'Clarify the ferry status')
        self.assertEqual(dry['status'], 'dry_run')
        (change,) = dry['result']['changes']
        self.assertEqual((change['before'], change['after']), (original['translated_text'], '渡船准备出发。'))
        self.assertIsNone(store.get_artifact(kind='sugarcube_revisions'))
        self.assertEqual(store.get_artifact(kind='sugarcube_check'), checked)
        with batch._durable_sync_writeback_lock(store):
            self.assertEqual(self.cli(*revise)[1]['error']['code'], 'SYNC_RUN_BUSY')
        with mock.patch.object(SyncRunStore, 'put_artifact', side_effect=OSError('interrupted before commit')):
            self.assertFalse(self.cli(*revise)[1]['ok'])
        self.assertIsNone(store.get_artifact(kind='sugarcube_revisions'))
        self.assertEqual(store.get_artifact(kind='sugarcube_check'), checked)
        self.assertEqual(self.cli(*revise, '--reason', 'Clarify the ferry status')[1]['status'], 'revised')
        self.assertEqual(self.cli(*revise)[1]['status'], 'no_work')
        _, current = self.cli('sugarcube-query', run, '--translation-contains', '渡船')
        (row,) = current['result']['matches']
        (saved,) = row['revision_history']
        self.assertEqual((row['candidate_id'], row['revision_source'], saved['source']), (item, 'manual', 'manual'))
        self.assertEqual(saved['reason'], 'Clarify the ferry status')
        self.assertIsNotNone(datetime.fromisoformat(saved['timestamp']).tzinfo)
        self.assertEqual(self.cli('sugarcube-revise', run, '--candidate-id', item,
                                  '--translated-text', original['translated_text'])[1]['status'], 'revised')
        self.assertEqual(self.cli('apply', run, '--force')[1]['error']['code'], 'STALE_CHECK')
        _, reverted = self.cli('sugarcube-query', run, '--candidate-id', item)
        (row,) = reverted['result']['matches']
        self.assertEqual(row['translated_text'], original['translated_text'])
        self.assertEqual(len(row['revision_history']), 2)
        self.assertEqual(store.list_item_results(), winners)
        self.assertEqual(self.check(run).read_bytes(), preview)
        self.model.assert_not_called()

    def test_manual_batch_patch_rechecks_structure_and_case_aware_quality(self):
        self.source.write_bytes(self.original.replace(
            b'The ferry is ready to leave.', b'Credits are due.\nThe ferry is ready to leave.',
        ).replace(b'</tw-storydata>', b'<tw-passagedata pid="3" name="Custom Room" tags="">'
                  b'&lt;&lt;customWidget&gt;&gt;</tw-passagedata></tw-storydata>'))
        (self.root / 'glossary.json').write_text(json.dumps({
            'normalize_map': {'Credits': '鸣谢', 'credits': '积分'},
            'case_sensitive': {'Credits': True, 'credits': True},
        }), encoding='utf-8')
        self.config['batch'] = {'quality_gate': {'rules': {'glossary_term_not_applied': 'blocker'}}}
        self.save_config()
        run = self.completed()
        self.model.reset_mock()
        _, queried = self.cli('sugarcube-query', run, '--source-contains', 'Credits are due.')
        (term,) = queried['result']['matches']
        _, queried = self.cli('sugarcube-query', run, '--source-contains', '$points points')
        (dynamic,) = queried['result']['matches']
        entries = [{'candidate_id': term['candidate_id'], 'translated_text': '应当列出鸣谢。'},
                   {'candidate_id': dynamic['candidate_id'], 'translated_text': '得分 $points，?name。'}]
        patch = self.root / 'patch.json'
        args = ('sugarcube-revise', run, '--patch', str(patch))
        from execution.sugarcube_product import build_snapshot

        snapshot = build_snapshot(self.config, self.config_file)
        excluded = next(row.candidate_id for row in snapshot.inventory.candidates
                        if row.classification != 'translatable')
        for item, message in (('not-a-candidate', 'Unknown'), (excluded, 'excluded'),
                              (term['candidate_id'], 'Duplicate')):
            with self.subTest(item=item):
                patch.write_text(json.dumps([entries[0], {**entries[1], 'candidate_id': item}]), encoding='utf-8')
                rejected = self.cli(*args)[1]
                self.assertIn(message, rejected['error']['message'])
                self.assertEqual(self.cli('sugarcube-query', run, '--candidate-id',
                                          term['candidate_id'])[1]['result']['matches'], [term])
        patch.write_text(json.dumps(entries), encoding='utf-8')
        self.assertEqual(self.cli(*args)[1]['result']['count'], 2)
        preview = self.check(run)
        self.assertIn('应当列出鸣谢。'.encode(), preview.read_bytes())

        patch = self.root / 'patch.jsonl'
        patch.write_text('\n'.join(json.dumps({**row, 'translated_text': bad}) for row, bad in
                                   zip(entries, ['Credits 应当给积分。', '删除了运行时变量。'], strict=True)), encoding='utf-8')
        self.assertEqual(self.cli('sugarcube-revise', run, '--patch', str(patch))[1]['result']['count'], 2)
        self.assertEqual(self.cli('apply', run, '--force')[1]['error']['code'], 'STALE_CHECK')
        _, structural = self.cli('check', run)
        self.assertEqual(structural['result']['check']['writeback_gate']['structural_blocker_count'], 1)
        self.assertNotIn('preview_html', structural['artifacts'])
        error = self.cli('apply', run, '--force')[1]['error']['message']
        self.assertIn('latest SugarCube check denied', error)
        self.assertIn(dynamic['candidate_id'], error)

        def correct(entry):
            return self.cli('sugarcube-revise', run, '--candidate-id', entry['candidate_id'],
                            '--translated-text', entry['translated_text'])[1]

        self.assertEqual(correct(entries[1])['status'], 'revised')
        _, mechanical = self.cli('check', run)
        self.assertEqual(mechanical['result']['check']['writeback_gate']['quality_blocker_count'], 1)
        findings = Path(mechanical['artifacts']['quality_findings']).read_text(encoding='utf-8').splitlines()
        evidence = [json.loads(r['evidence']) for r in map(json.loads, findings)
                    if r['rule_id'] == 'glossary_term_not_applied']
        self.assertEqual(evidence, [{'source': 'Credits', 'target': '鸣谢'}])
        self.assertFalse(self.cli('apply', run, '--force')[1]['ok'])
        self.assertFalse(self.output.exists())
        self.assertEqual(correct(entries[0])['status'], 'revised')
        reviewed = self.check(run).read_bytes()
        self.assertEqual(self.cli('apply', run)[1]['status'], 'applied')
        self.assertEqual(self.output.read_bytes(), reviewed)
        self.assertIn('得分 $points，?name。'.encode(), reviewed)
        self.model.assert_not_called()

    def test_inline_prose_survives_frozen_request_and_gated_writeback(self):
        old_line = b'The ferry is ready to leave.'
        source_rows = b"Keep //both// gates ''closed''.\n  \\&gt; \tExamine the chart.\n''Background''"
        source = self.original.replace(old_line, source_rows)
        self.assertNotEqual(source, self.original)
        self.source.write_bytes(source)

        run = self.completed()
        payload = json.loads(self.model.call_args.args[0]['contents'])
        targets = payload['targets']
        (sentence,) = [row for row in targets if row['text'].startswith('Keep ')]
        self.assertEqual(sentence['text'], 'Keep {{sc:1:open}}both{{sc:2:close}} gates {{sc:3:open}}closed{{sc:4:close}}.')
        self.assertEqual(sentence['placeholders'], ['{{sc:1:open}}', '{{sc:2:close}}', '{{sc:3:open}}', '{{sc:4:close}}'])
        self.assertIn('Examine the chart.', {row['text'] for row in targets})
        self.assertIn('Background', {row['text'] for row in targets})

        preview = self.check(run)
        _, applied = self.cli('apply', run)
        self.assertEqual(applied['status'], 'applied', applied)
        output = self.output.read_bytes()
        self.assertEqual(output, preview.read_bytes())
        self.assertEqual(self.source.read_bytes(), source)
        self.assertIn("译文 Keep //both// gates ''closed''.\n  \\&gt; \t译文 Examine the chart.\n''译文 Background''".encode(), output)
        self.assertNotIn(b'{{sc:', output)

    def test_link_labels_reach_the_model_and_preserve_targets_through_apply(self):
        source_rows = (
            b'[[Go back! -&gt; Trip&#32;Record]]\n'
            b'&lt;&lt;link&quot;View log&quot; &quot;Trip Record&quot;&gt;&gt;&lt;&lt;/link&gt;&gt;\n'
            b'&lt;&lt;link &quot;Leave&quot;  $Destination&gt;&gt;&lt;&lt;/link&gt;&gt;\n'
            b'&lt;&lt;link &quot;\\&quot;Status\\&quot; mode&quot;&gt;&gt;&lt;&lt;/link&gt;&gt;'
        )
        source = self.original.replace(b'The ferry is ready to leave.', source_rows)
        self.assertNotEqual(source, self.original)
        self.source.write_bytes(source)
        run = self.completed()
        target_texts = set()
        for call in self.model.call_args_list:
            payload = json.loads(call.args[0]['contents'])
            target_texts.update(row['text'] for row in payload['targets'])
        self.assertTrue({'Go back!', 'View log', 'Leave', '"Status" mode'} <= target_texts)
        self.assertNotIn('$Destination', target_texts)

        preview = self.check(run)
        _, applied = self.cli('apply', run)
        self.assertEqual(applied['status'], 'applied', applied)
        output = self.output.read_bytes()
        self.assertEqual(output, preview.read_bytes())
        self.assertEqual(self.source.read_bytes(), source)
        for portion in (
            '[[&quot;译文 Go back!&quot; -&gt; Trip&#32;Record]]',
            '&lt;&lt;link&quot;译文 View log&quot; &quot;Trip Record&quot;&gt;&gt;',
            '&lt;&lt;link &quot;译文 Leave&quot;  $Destination&gt;&gt;',
            '&lt;&lt;link &quot;译文 \\"Status\\" mode&quot;&gt;&gt;',
        ):
            self.assertIn(portion.encode(), output)

    def test_preflight_and_direct_start_block_over_budget_without_dispatch(self):
        self.approve()
        _, default = self.cli('translate-preflight', '--strategy', 'sync')
        self.assertEqual(default['result']['run_budget']['max_total_attempts_per_run'], 100)
        self.assertEqual(default['result']['run_budget']['max_elapsed_seconds'], 3600)
        self.assertEqual(default['result']['run_budget']['max_in_flight'], 1)
        self.config['sugarcube'].update(request_grouping='scene', max_total_attempts_per_run=1, max_in_flight=3)
        self.save_config()
        _, preflight = self.cli('translate-preflight', '--strategy', 'sync')
        self.assertEqual(preflight['status'], 'blocked', preflight)
        budget = preflight['result']['run_budget']
        self.assertEqual(budget['initial_requests'], 2)
        self.assertEqual(budget['retry_headroom'], 0)
        self.assertEqual(budget['recommended_minimum_attempts'], 3)
        self.assertEqual(budget['max_in_flight'], 3)
        risk = next(row for row in preflight['result']['risks'] if row['code'] == 'SUGARCUBE_RUN_ATTEMPT_LIMIT')
        self.assertIn('sugarcube.max_total_attempts_per_run 至少设为 3', risk['message'])
        _, started = self.cli('sync-start')
        self.assertEqual(started['error']['code'], 'SYNC_RUN_BUDGET_EXHAUSTED', started)
        self.assertEqual(started['error']['message'], risk['message'])
        self.assertEqual({field: started['error']['details'][field] for field in budget}, budget)
        self.model.assert_not_called()
        self.assertFalse((self.root / 'logs/sync_runs').exists())

    def test_preflight_text_and_offline_batch_run_budget_parity(self):
        self.approve()
        self.config['sugarcube'].update(request_grouping='scene', max_total_attempts_per_run=1)
        self.config['sync'] = {'chunk_size': 1}
        self.save_config()

        _, sync_json = self.cli('translate-preflight', '--strategy', 'sync')
        self.assertEqual(sync_json['status'], 'blocked', sync_json)
        self.assertTrue(sync_json['result']['run_budget']['blocked'])

        sync_out, sync_err = StringIO(), StringIO()
        with redirect_stdout(sync_out), redirect_stderr(sync_err):
            sync_code = batch.main(['translate-preflight', '--strategy', 'sync', '--non-interactive'])
        self.assertEqual(sync_code, 0, sync_out.getvalue() + sync_err.getvalue())
        sync_text = sync_out.getvalue()
        self.assertIn('Run budget:', sync_text)
        self.assertIn('预算来源：', sync_text)
        self.assertIn('Glossary:', sync_text)
        self.assertIn('[error] SUGARCUBE_RUN_ATTEMPT_LIMIT:', sync_text)

        _, batch_json = self.cli('translate-preflight', '--strategy', 'gemini_batch')
        self.assertEqual(batch_json['status'], 'ready', batch_json)
        batch_result = batch_json['result']
        self.assertIn('offline_batch', batch_result)
        self.assertIn('run_budget', batch_result)
        self.assertIsNone(batch_result['run_budget'])
        self.assertNotIn(
            'SUGARCUBE_RUN_ATTEMPT_LIMIT',
            [risk['code'] for risk in batch_result['risks']],
        )

        batch_out, batch_err = StringIO(), StringIO()
        with redirect_stdout(batch_out), redirect_stderr(batch_err):
            batch_code = batch.main(['translate-preflight', '--strategy', 'gemini_batch', '--non-interactive'])
        self.assertEqual(batch_code, 0, batch_out.getvalue() + batch_err.getvalue())
        batch_text = batch_out.getvalue()
        self.assertNotIn('Run budget:', batch_text)
        self.assertIn('Glossary:', batch_text)
        self.assertTrue(
            any(part['file'] in batch_text for part in batch_result['offline_batch']['parts'])
        )
        self.model.assert_not_called()

    def test_retries_consume_budget_and_derive_reuses_completed_results(self):
        self.approve()
        self.config['sugarcube'].update(request_grouping='scene', max_total_attempts_per_run=2)
        self.save_config()
        _, preflight = self.cli('translate-preflight', '--strategy', 'sync')
        risk = next(row for row in preflight['result']['risks'] if row['code'] == 'SUGARCUBE_RUN_ATTEMPT_LIMIT')
        self.assertEqual(risk['severity'], 'warning')
        self.assertNotEqual(preflight['status'], 'blocked', preflight)
        self.config['sugarcube']['max_total_attempts_per_run'] = 3
        self.save_config()

        def rate_limit_second_request(payload, *_args, **_kwargs):
            if self.model.call_count > 1:
                raise ProviderFailure(ErrorCategory.RATE_LIMIT, 'mock_rate_limit', retry_after_seconds=0)
            return self.respond(payload)

        self.model.side_effect = rate_limit_second_request
        _, started = self.cli('sync-start')
        self.assertEqual(started['status'], 'completed_with_errors', started)
        run_id = started['result']['run_id']
        store = SyncRunStore(self.root / 'logs/sync_runs', run_id)
        attempts = store.list_attempts()
        self.assertEqual(len(attempts), 3)
        retries = [row for row in attempts if row['error_reason_code'] == 'mock_rate_limit']
        self.assertEqual(len({row['request_id'] for row in retries}), 1)
        self.assertEqual([row['ordinal'] for row in retries], [1, 2])
        self.assertEqual(self.model.call_count, 3)
        self.assertIn('run_policy.max_attempts', {
            json.loads(event['safe_details_json']).get('reason_code') for event in store.list_events()
        })
        accepted = {row['item_id'] for row in store.list_item_results()}
        self.assertTrue(accepted)
        _, checked = self.cli('check', run_id)
        self.assertEqual(checked['result']['check']['writeback_gate']['decision'], 'deny', checked)

        self.config['sugarcube'].update(max_total_attempts_per_run=4, max_in_flight=3)
        self.save_config()
        self.model.reset_mock()
        self.model.side_effect = self.respond
        _, derived = self.cli('sync-derive', run_id)
        self.assertEqual(derived['status'], 'completed', derived)
        new_id = derived['result']['run_id']
        new_store = SyncRunStore(self.root / 'logs/sync_runs', new_id)
        policy = json.loads(new_store.get_run()['policy_json'])
        self.assertEqual((policy['max_total_attempts_per_run'], policy['max_in_flight']), (4, 3))
        self.assertEqual(json.loads(store.get_run()['policy_json'])['max_in_flight'], 1)
        self.model.assert_called_once()
        prompt = json.loads(self.model.call_args.args[0]['contents'])
        self.assertTrue(accepted.isdisjoint(prompt['expected_ids']))
        self.assertEqual(accepted, {
            result['item_id'] for result in new_store.list_item_results()
            if result['reused_from_run_id'] == run_id
        })
        preview = self.check(new_id)
        _, applied = self.cli('apply', new_id)
        self.assertEqual(applied['status'], 'applied', applied)
        self.assertEqual(self.output.read_bytes(), preview.read_bytes())
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_sugarcube_preflight_and_derive_match_on_model_change_reuse(self):
        self.approve()
        self.config['sugarcube'].update(request_grouping='scene', max_total_attempts_per_run=3)
        self.config['model_routing'] = {
            'schema_version': 1,
            'providers': {'gemini': {
                'label': 'Gemini', 'adapter': 'gemini', 'provider': 'gemini',
                'credential_ref': {'kind': 'api_keys_json', 'name': 'api_keys'},
            }},
            'profiles': {'same': {'label': 'Gemini', 'provider_id': 'gemini', 'model': 'gemini-3.1-flash-lite'}},
            'defaults': {'primary_profile_id': 'same', 'execution_strategy': 'sync'},
            'legacy_entrypoints': {'sync_profile_id': 'same', 'batch_profile_id': 'same'},
            'routes': {},
        }
        self.save_config()

        def fail_second_request(payload, *_args, **_kwargs):
            if self.model.call_count > 1:
                raise ProviderFailure(ErrorCategory.CONTENT_POLICY, 'blocked')
            return self.respond(payload)

        self.model.side_effect = fail_second_request
        _, started = self.cli('sync-start')
        self.assertEqual(started['status'], 'completed_with_errors', started)
        run_id = started['result']['run_id']
        store = SyncRunStore(self.root / 'logs/sync_runs', run_id)
        accepted = {row['item_id'] for row in store.list_item_results()}
        self.assertTrue(accepted)
        total_items = int(started['result']['progress']['items']['expected'])
        remaining = total_items - len(accepted)
        self.assertGreater(remaining, 0)

        # Switch model and tighten budget so only 1 remaining scene request fits.
        self.config['model_routing']['profiles']['same']['model'] = 'gemini-3.5-pro'
        self.config['sugarcube']['max_total_attempts_per_run'] = 1
        self.save_config()
        self.model.reset_mock()
        self.model.side_effect = self.respond

        # Without opt-in: preflight, preview, and derive all report 0 reused and block.
        _, pre_no_opt = self.cli('translate-preflight', '--strategy', 'sync', '--derive-from', run_id)
        self.assertEqual(pre_no_opt['status'], 'blocked', pre_no_opt)
        budget_no_opt = pre_no_opt['result']['run_budget']
        self.assertTrue(budget_no_opt['blocked'])
        self.assertEqual(budget_no_opt['reused_items'], 0)
        self.assertEqual(budget_no_opt['pending_dispatch_items'], total_items)
        self.assertEqual(budget_no_opt['initial_requests'], 2)

        _, prev_no_opt = self.cli('sync-derive', run_id, '--preview')
        self.assertEqual(prev_no_opt['result']['summary']['reusable_translation_items'], 0)
        self.assertEqual(prev_no_opt['result']['summary']['retranslate_items'], total_items)
        self.assertEqual(prev_no_opt['result']['run_budget']['blocked'], True)
        self.assertEqual(prev_no_opt['result']['run_budget']['initial_requests'], 2)

        _, blocked_derive = self.cli('sync-derive', run_id)
        self.assertEqual(blocked_derive['error']['code'], 'SYNC_RUN_BUDGET_EXHAUSTED', blocked_derive)
        self.assertEqual(
            {k: blocked_derive['error']['details'][k] for k in budget_no_opt},
            budget_no_opt,
        )
        self.model.assert_not_called()

        # With opt-in: preflight, preview, and derive agree on reuse counts and allow the 1-request run.
        _, pre_opt = self.cli(
            'translate-preflight', '--strategy', 'sync', '--derive-from', run_id,
            '--reuse-accepted-on-model-change',
        )
        self.assertNotEqual(pre_opt['status'], 'blocked', pre_opt)
        budget_opt = pre_opt['result']['run_budget']
        self.assertFalse(budget_opt['blocked'])
        self.assertEqual(budget_opt['reused_items'], len(accepted))
        self.assertEqual(budget_opt['pending_dispatch_items'], remaining)
        self.assertEqual(budget_opt['initial_requests'], 1)

        _, prev_opt = self.cli(
            'sync-derive', run_id, '--preview', '--reuse-accepted-on-model-change',
        )
        self.assertEqual(prev_opt['result']['summary']['reusable_translation_items'], len(accepted))
        self.assertEqual(prev_opt['result']['summary']['retranslate_items'], remaining)
        self.assertEqual(prev_opt['result']['run_budget']['blocked'], False)
        self.assertEqual(prev_opt['result']['run_budget']['initial_requests'], 1)

        _, derived = self.cli('sync-derive', run_id, '--reuse-accepted-on-model-change')
        self.assertEqual(derived['status'], 'completed', derived)
        self.model.assert_called_once()
        prompt = json.loads(self.model.call_args.args[0]['contents'])
        self.assertEqual(len(prompt['expected_ids']), remaining)
        self.assertTrue(accepted.isdisjoint(prompt['expected_ids']))
        derive_summary = derived['result']['derive_reuse']['summary']
        self.assertEqual(derive_summary['reusable_translation_items'], len(accepted))
        self.assertEqual(derive_summary['retranslate_items'], remaining)
        new_store = SyncRunStore(self.root / 'logs/sync_runs', derived['result']['run_id'])
        new_items = new_store.list_item_results()
        reused_ids = {r['item_id'] for r in new_items if r['reused_from_run_id'] == run_id}
        fresh_ids = {r['item_id'] for r in new_items if r['winner_attempt_id']}
        self.assertEqual(reused_ids, accepted)
        self.assertEqual(fresh_ids, set(prompt['expected_ids']))
        self.assertEqual(reused_ids & fresh_ids, set())
        self.assertEqual(len(reused_ids | fresh_ids), total_items)

    def test_project_time_budget_stops_dispatch_and_can_be_raised_for_derive(self):
        self.approve()
        self.config['sugarcube'].update(request_grouping='scene', max_elapsed_seconds=1)
        self.save_config()
        with mock.patch('execution.sync_run_store.datetime', wraps=datetime) as clock:
            clock.now.side_effect = datetime.now

            def respond_after_deadline(payload, *_args, **_kwargs):
                clock.now.side_effect = lambda tz: datetime.now(tz) + timedelta(seconds=2)
                return self.respond(payload)

            self.model.side_effect = respond_after_deadline
            _, stopped = self.cli('sync-start')
        self.assertEqual(stopped['status'], 'completed_with_errors', stopped)
        self.model.assert_called_once()
        run_id = stopped['result']['run_id']
        store = SyncRunStore(self.root / 'logs/sync_runs', run_id)
        self.assertEqual(json.loads(store.get_run()['policy_json'])['max_elapsed_seconds'], 1)
        self.assertIn('run_budget_exhausted.time', {
            json.loads(event['safe_details_json']).get('reason_code') for event in store.list_events()
        })
        self.config['sugarcube']['max_elapsed_seconds'] = 7200
        self.save_config()
        self.model.reset_mock()
        self.model.side_effect = self.respond
        _, resumed = self.cli('sync-resume', run_id)
        self.assertEqual(resumed['status'], 'completed_with_errors', resumed)
        self.model.assert_not_called()
        _, derived = self.cli('sync-derive', run_id)
        self.assertEqual(derived['status'], 'completed', derived)
        self.model.assert_called_once()
        self.check(derived['result']['run_id'])

    def test_budget_overrides_require_positive_integers(self):
        for key, invalid in (
            ('max_total_attempts_per_run', 0), ('max_total_attempts_per_run', True),
            ('max_elapsed_seconds', '7200'), ('max_elapsed_seconds', 1.5),
            ('max_in_flight', 0), ('max_in_flight', -1), ('max_in_flight', True),
            ('max_in_flight', '3'), ('max_in_flight', 1.5), ('max_in_flight', None),
        ):
            with self.subTest(key=key, invalid=invalid):
                self.config['sugarcube'][key] = invalid
                self.save_config()
                _, preflight = self.cli('translate-preflight', '--strategy', 'sync')
                self.assertFalse(preflight['ok'], preflight)
                self.assertIn(f'sugarcube.{key}', preflight['error']['message'])
                del self.config['sugarcube'][key]
        self.model.assert_not_called()

    def test_context_budget_limits_input_when_provider_window_is_larger(self):
        self.approve()
        freeze = runtime.freeze_translation_routing_plan

        def freeze_with_budget(*args, **kwargs):
            plan = freeze(*args, **kwargs)
            return replace(plan, capabilities={
                key: replace(value, context_limit_tokens=100_000, context_budget_tokens=1_000)
                for key, value in plan.capabilities.items()
            })

        with mock.patch.object(runtime, 'freeze_translation_routing_plan', side_effect=freeze_with_budget):
            _, started = self.cli('sync-start')
        self.assertFalse(started['ok'], started)
        self.assertIn('target_exceeds_token_budget', started['error']['message'])
        self.model.assert_not_called()

    def test_relative_stylesheet_blocks_relocated_html_before_dispatch(self):
        self.source.write_bytes(self.original.replace(
            b'</head>', b'<link rel="stylesheet" href="theme.css"></head>', 1,
        ))
        (self.root / 'theme.css').write_text('body { color: navy; }', encoding='utf-8')
        self.approve()
        _, doctor = self.cli('doctor')
        self.assertEqual(doctor['result']['engine_status']['status'], 'blocked', doctor)
        self.assertIn('engine.sugarcube.relative_resources', [
            issue['code'] for issue in doctor['result']['engine_status']['issues']
        ])
        _, started = self.cli('sync-start')
        self.assertFalse(started['ok'], started)
        self.assertIn('relative resource', started['error']['message'])
        self.model.assert_not_called()
        self.assertFalse(self.output.exists())

        # Simulate a run and allowing check created before relocation was validated.
        with mock.patch('execution.sugarcube_product.relative_resource_kinds', return_value=()):
            _, legacy_run = self.cli('sync-start')
            self.assertEqual(legacy_run['status'], 'completed', legacy_run)
            run = legacy_run['result']['run_id']
            self.check(run)
        _, denied_apply = self.cli('apply', run, '--force')
        self.assertFalse(denied_apply['ok'], denied_apply)
        self.assertIn('relative resource', denied_apply['error']['message'])
        _, checked = self.cli('check', run)
        self.assertEqual(checked['result']['check']['writeback_gate']['decision'], 'deny', checked)
        self.assertNotIn('preview_html', checked['artifacts'])
        self.assertFalse(self.output.exists())

    def check(self, run):
        _, checked = self.cli('check', run)
        self.assertIn('check', checked['result'], checked)
        self.assertEqual(checked['result']['check']['writeback_gate']['decision'], 'allow', checked)
        return Path(checked['artifacts']['preview_html'])


    def test_builtin_ui_setting_is_bound_to_the_checked_sync_export(self):
        source = b"\xef\xbb\xbf" + self.original.replace(b"</body>", RUNTIME_TAG.encode() + b"</body>")
        self.source.write_bytes(source)
        run = self.completed()
        untranslated_ui = self.check(run).read_bytes()
        self.assertIn(RUNTIME_TAG.encode(), untranslated_ui)
        self.config['sugarcube']['localize_builtin_ui'] = True
        self.save_config()
        with fixture_runtime_digests():
            self.assertEqual(self.cli('apply', run, '--force')[1]['error']['code'], 'STALE_CHECK')
            self.assertFalse(self.output.exists())
            preview = self.check(run).read_bytes()
            self.assertTrue(preview.startswith(b"\xef\xbb\xbf"))
            self.assertIn(rb'textSave:"\u5b58\u6863"', preview)
            self.assertEqual(read_story(preview.decode('utf-8-sig')).passages,
                             read_story(untranslated_ui.decode('utf-8-sig')).passages)
            self.assertTrue(self.cli('apply', run)[1]['ok'])
        self.assertEqual(self.output.read_bytes(), preview)
        self.assertEqual(self.source.read_bytes(), source)

    def test_enabled_builtin_ui_blocks_check_when_runtime_is_missing(self):
        run = self.completed()
        self.config['sugarcube']['localize_builtin_ui'] = True
        self.save_config()
        _, checked = self.cli('check', run)
        gate = checked['result']['check']['writeback_gate']
        self.assertEqual(gate['decision'], 'deny', checked)
        self.assertIn('one inline script-sugarcube', gate['reason'])
        self.assertFalse((checked.get('artifacts') or {}).get('preview_html'))
        self.assertEqual(self.cli('apply', run, '--force')[1]['error']['code'], 'STALE_CHECK')
        self.assertFalse(self.output.exists())

    def test_builtin_ui_uses_the_same_bound_preview_for_batch(self):
        source = self.original.replace(b"</body>", RUNTIME_TAG.encode() + b"</body>")
        self.source.write_bytes(source)
        self.config['sugarcube']['localize_builtin_ui'] = True
        self.save_config()
        target = str(self.build_fake_batch(max_requests=30) / 'manifest.json')
        remote = FakeGeminiBatch()
        with mock.patch.object(batch, 'create_batch_client', return_value=remote):
            _, sent = self.cli('submit', target, '--part', '1')
            self.assertTrue(sent['ok'], sent)
            remote.complete(sent['result']['parts'][0]['job_name'], translate=lambda row: row['text'])
            self.assertEqual(self.cli('download', target, '--part', '1')[1]['status'], 'complete')
        with fixture_runtime_digests():
            preview = self.check(target).read_bytes()
            self.assertIn(rb'textSave:"\u5b58\u6863"', preview)
            self.assertTrue(self.cli('apply', target)[1]['ok'])
        self.assertEqual(self.output.read_bytes(), preview)
        self.assertEqual(self.source.read_bytes(), source)

    def test_doctor_start_check_preview_apply(self):
        _, doctor = self.cli('doctor')
        self.assertEqual(doctor['result']['engine_status']['status'], 'blocked', doctor)
        _, preflight = self.cli('translate-preflight', '--strategy', 'sync')
        self.assertEqual(preflight['status'], 'blocked', preflight)
        self.model.assert_not_called()
        run = self.completed()
        _, doctor = self.cli('doctor')
        self.assertEqual(doctor['result']['engine_status']['status'], 'ready', doctor)
        self.assertEqual(doctor['result']['sugarcube']['format_version'], '2.37.3')
        self.assertEqual(doctor['result']['sugarcube']['request_grouping'], 'file_order')
        plan = SyncRunStore(self.root / 'logs/sync_runs', run).get_plan(verify_hash=True)
        self.assertEqual(plan['plan']['context_policy']['request_grouping'], 'file_order')
        self.assertEqual(self.model.call_count, 1)
        _, premature = self.cli('apply', run, '--force')
        self.assertNotEqual(premature['status'], 'applied', premature)
        preview = self.check(run)
        self.assertFalse(self.output.exists())
        self.assertEqual(preview.read_bytes().count(b'$points points, ?name.'), 1)
        _, applied = self.cli('apply', run)
        self.assertEqual(applied['status'], 'applied', applied)
        self.assertEqual(self.output.read_bytes(), preview.read_bytes())
        self.assertEqual(self.source.read_bytes(), self.original)
        _, repeated = self.cli('apply', run)
        self.assertEqual(repeated['status'], 'already_applied', repeated)
        _, rechecked = self.cli('check', run)
        self.assertEqual(rechecked['status'], 'already_applied', rechecked)

    def test_quote_entity_translations_reach_checked_sync_and_batch_exports(self):
        source_line = b'The ferryman&#39;s &quot;note&quot; is //on the crate// beside __the rope__.'
        sample = self.original.replace(
            b'The ferry is ready to leave.', source_line,
        )
        self.source.write_bytes(sample)
        self.approve()

        def translate(row):
            if not row['text'].startswith('The ferryman'):
                return row['text']
            self.assertEqual(row['text'], (
                'The ferryman\'s "note" is {{sc:1:open}}on the crate{{sc:2:close}} '
                'beside {{sc:3:open}}the rope{{sc:4:close}}.'
            ))
            return '船夫的“便条”在{{sc:1:open}}箱子上{{sc:2:close}}，靠近{{sc:3:open}}绳索{{sc:4:close}}。'

        def respond(payload, *_args, **_kwargs):
            self.assertIn('Adapt ordinary body punctuation', payload['system_instruction'])
            return {'parsed': {'translations': [
                {'id': row['occurrence_id'], 'translation': translate(row)}
                for row in json.loads(payload['contents'])['targets']
            ]}}

        with mock.patch.object(self.model, 'side_effect', respond):
            _, started = self.cli('sync-start')
        self.assertEqual(started['status'], 'completed', started)
        run = started['result']['run_id']
        self.assertFalse(self.cli('apply', run, '--force')[1]['ok'])
        preview = self.check(run)
        expected = sample.replace(source_line, '船夫的“便条”在//箱子上//，靠近__绳索__。'.encode())
        self.assertEqual(preview.read_bytes(), expected)
        self.assertTrue(self.cli('apply', run)[1]['ok'])
        self.assertEqual(self.output.read_bytes(), expected)

        self.output = self.root / 'build' / 'batch.html'
        self.config['sugarcube']['output_html'] = str(self.output)
        self.save_config()
        target = str(self.build_fake_batch(max_requests=10) / 'manifest.json')
        remote = FakeGeminiBatch()
        with mock.patch.object(batch, 'create_batch_client', return_value=remote):
            _, sent = self.cli('submit', target, '--part', '1')
            self.assertTrue(sent['ok'], sent)
            remote.complete(sent['result']['parts'][0]['job_name'], translate=translate)
            _, imported = self.cli('download', target, '--part', '1')
        self.assertEqual(imported['status'], 'complete', imported)
        self.assertEqual(self.check(target).read_bytes(), expected)
        self.assertTrue(self.cli('apply', target)[1]['ok'])
        self.assertEqual(self.output.read_bytes(), expected)
        self.assertEqual(self.source.read_bytes(), sample)

    def test_top_level_replace_exposes_surrounding_targets_through_checked_sync(self):
        block = (b'&lt;&lt;replace &quot;#badge&quot;&gt;&gt;Counter status. '
                 b'&lt;&lt;include &quot;Trip Record&quot;&gt;&gt;&lt;&lt;/replace&gt;&gt;')
        original = b'The ferry is ready to leave.'
        row = (b'The courier arrived.\n' + block + b'\nThe parcel is on the pier.\n'
               b'&lt;&lt;link &quot;Read the log&quot; &quot;Trip Record&quot;&gt;&gt;'
               b'&lt;&lt;set $route to 3&gt;&gt;&lt;&lt;/link&gt;&gt;')
        sample = self.original.replace(original, row)
        self.source.write_bytes(sample)
        self.approve()
        received = []

        def respond(payload, *_args, **_kwargs):
            prompt = json.loads(payload['contents'])
            received.extend(target['text'] for target in prompt['targets'])
            self.assertNotIn('Counter status', payload['contents'])
            return self.respond(payload, *_args, **_kwargs)

        with mock.patch.object(self.model, 'side_effect', respond):
            _, started = self.cli('sync-start')
        self.assertEqual(started['status'], 'completed', started)
        for text in ('The courier arrived.', 'The parcel is on the pier.', 'Read the log'):
            self.assertIn(text, received)
        run = started['result']['run_id']
        self.assertFalse(self.cli('apply', run, '--force')[1]['ok'])
        output = self.check(run).read_bytes()
        self.assertEqual(output.count(block), 1)
        self.assertIn('译文 Read the log'.encode(), output)
        self.assertTrue(self.cli('apply', run)[1]['ok'])
        self.assertEqual(self.output.read_bytes(), output)
        self.assertEqual(self.source.read_bytes(), sample)

    def test_switch_branches_survive_checked_sync_export(self):
        markup = (
            '<<switch $weather>>Ignored prelude.\n'
            '<<case "rain" "storm">>The pier is wet.\n'
            '<<link "Read the log" "Trip Record">><<set $route to 1>><</link>>\n'
            '<<default>>The harbor is quiet.\n<</switch>>'
        )
        sample = self.original.replace(b'The ferry is ready to leave.', escape(markup).encode())
        self.source.write_bytes(sample)
        self.approve()
        translations = {'The pier is wet.': '码头湿透了。', 'Read the log': '打开日志',
                        'The harbor is quiet.': '港口很安静。'}
        seen = []

        def respond(payload, *_args, **_kwargs):
            prompt = json.loads(payload['contents'])
            seen.extend(row['text'] for row in prompt['targets'] if row['text'] in translations)
            self.assertNotIn('Ignored prelude.', payload['contents'])
            return {'parsed': {'translations': [
                {'id': row['occurrence_id'], 'translation': translations.get(row['text'], row['text'])}
                for row in prompt['targets']
            ]}}

        with mock.patch.object(self.model, 'side_effect', respond):
            _, started = self.cli('sync-start')
        self.assertEqual(started['status'], 'completed', started)
        self.assertCountEqual(seen, translations.keys())
        run = started['result']['run_id']
        self.assertFalse(self.cli('apply', run, '--force')[1]['ok'])
        expected = sample
        for before, after in translations.items():
            expected = expected.replace(before.encode(), after.encode())
        self.assertEqual(self.check(run).read_bytes(), expected)
        self.source.write_bytes(sample.replace(b'$weather', b'$changed'))
        self.assertFalse(self.cli('apply', run, '--force')[1]['ok'])
        self.assertFalse(self.output.exists())
        self.source.write_bytes(sample)
        self.assertTrue(self.cli('apply', run)[1]['ok'])
        self.assertEqual(self.output.read_bytes(), expected)
        self.assertEqual(self.source.read_bytes(), sample)

    def test_stale_body_extraction_binding_requires_new_coverage_and_run(self):
        with mock.patch.object(SugarCubeAdapter, 'behavior_digest', return_value='previous-extraction'):
            run = self.completed()
            self.check(run)
        self.model.reset_mock()
        _, status = self.cli('coverage-status')
        self.assertEqual(status['result']['gate']['review_status'], 'stale', status)
        self.assertFalse(self.cli('apply', run, '--force')[1]['ok'])
        self.approve()
        self.assertFalse(self.cli('apply', run, '--force')[1]['ok'])
        self.assertFalse(self.output.exists())
        self.model.assert_not_called()

    def test_preflight_sync_and_check_share_case_and_boundary_rules(self):
        self.source.write_bytes(self.original.replace(
            b'The ferry is ready to leave.', b'The ferry costs credits. Show us the painting.', 1,
        ))
        self.glossary(Credits='积分', US='美国', art='艺术')
        self.approve()
        _, preflight = self.cli('translate-preflight', '--strategy', 'sync')
        self.assertEqual(preflight['status'], 'ready', preflight)
        self.assertEqual(preflight['result']['glossary']['matched'], 1)
        self.model.assert_not_called()

        _, started = self.cli('sync-start')
        self.assertEqual(started['status'], 'completed', started)
        sent = json.loads(self.model.call_args.args[0]['contents'])
        self.assertEqual(sent['project_context']['glossary'], [
            {'kind': 'normalize', 'source': 'Credits', 'target': '积分'},
        ])
        run = started['result']['run_id']
        preview = self.check(run)
        findings = [json.loads(line) for line in preview.with_name('sugarcube_quality.jsonl')
                    .read_text(encoding='utf-8').splitlines()]
        evidence = [json.loads(finding['evidence']) for finding in findings
                    if finding['reason_code'] == 'quality.glossary.term_not_applied']
        self.assertEqual(evidence, [{'source': 'Credits', 'target': '积分'}])

    def test_changed_preview_source_or_output_blocks_writeback(self):
        run = self.completed()
        preview = self.check(run)
        preview.write_bytes(preview.read_bytes() + b'\n')
        _, denied = self.cli('apply', run, '--force')
        self.assertNotEqual(denied['status'], 'applied', denied)
        self.check(run)
        results = preview.with_name('results.jsonl')
        result_bytes = results.read_bytes()
        results.write_bytes(result_bytes + b'\n')
        _, denied = self.cli('apply', run, '--force')
        self.assertNotEqual(denied['status'], 'applied', denied)
        results.write_bytes(result_bytes)
        self.source.write_bytes(self.original + b'\n')
        _, denied = self.cli('apply', run)
        self.assertNotEqual(denied['status'], 'applied', denied)
        self.source.write_bytes(self.original)
        self.output.parent.mkdir(exist_ok=True)
        self.output.write_bytes(b'external output')
        _, denied = self.cli('apply', run, '--force')
        self.assertNotEqual(denied['status'], 'applied', denied)
        self.assertEqual(self.output.read_bytes(), b'external output')

    def test_denied_check_supersedes_previous_acceptance(self):
        run = self.completed()
        self.check(run)
        self.config['sugarcube']['output_html'] = 'source.html'
        self.save_config()
        _, checked = self.cli('check', run)
        self.assertEqual(checked['result']['check']['writeback_gate']['decision'], 'deny', checked)
        self.config['sugarcube']['output_html'] = 'build/zh.html'
        self.save_config()
        _, denied = self.cli('apply', run, '--force')
        self.assertNotEqual(denied['status'], 'applied', denied)
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertFalse(self.output.exists())

    def test_resume_uses_the_frozen_plan_after_start_stops_before_dispatch(self):
        self.approve()
        self.glossary(ferry='旧渡船')
        self.macro('Use the original tone.')
        self.config['model_routing'] = {
            'schema_version': 1,
            'providers': {'gemini': {
                'label': 'Gemini', 'adapter': 'gemini', 'provider': 'gemini',
                'credential_ref': {'kind': 'api_keys_json', 'name': 'api_keys'},
            }},
            'profiles': {'legacy-sync': {
                'label': 'Gemini', 'provider_id': 'gemini', 'model': 'gemini-3.1-flash-lite',
            }},
            'defaults': {'primary_profile_id': 'legacy-sync', 'execution_strategy': 'sync'},
            'legacy_entrypoints': {'sync_profile_id': 'legacy-sync', 'batch_profile_id': 'legacy-sync'},
            'routes': {},
        }
        self.config['sugarcube'].update(request_grouping='scene', max_total_attempts_per_run=2,
                                        max_elapsed_seconds=7200, max_in_flight=2)
        self.save_config()
        marker = self.root / 'run_id.json'
        marker.write_text('{}', encoding='utf-8')
        _, failed = self.cli('sync-start', '--run-id-file', str(marker))
        self.assertEqual(failed['error']['code'], 'SYNC_RUN_ID_FILE_FAILED', failed)
        self.model.assert_not_called()
        run = failed['error']['details']['run_id']
        plan = SyncRunStore(self.root / 'logs/sync_runs', run).get_plan(verify_hash=True)
        self.assertEqual(plan['plan']['context_policy']['request_grouping'], 'scene')
        del self.config['sugarcube']['request_grouping']
        self.config['sugarcube'].update(max_total_attempts_per_run=1, max_elapsed_seconds=1, max_in_flight=1)
        self.save_config()
        self.glossary(ferry='新渡船')
        # A changed file, even an unreadable one, cannot affect frozen requests.
        (self.root / 'macro_setting.md').write_bytes(b'\xff')
        overlap = Barrier(2, timeout=10)

        def respond_concurrently(payload, *_args, **_kwargs):
            overlap.wait()
            return self.respond(payload)

        self.model.side_effect = respond_concurrently
        with mock.patch('execution.sugarcube_sync.build_sugarcube_request_preview') as replan:
            _, resumed = self.cli('sync-resume', run)
        replan.assert_not_called()
        self.assertEqual(resumed['status'], 'completed', resumed)
        policy = json.loads(SyncRunStore(self.root / 'logs/sync_runs', run).get_run()['policy_json'])
        self.assertEqual((policy['max_total_attempts_per_run'], policy['max_elapsed_seconds']), (2, 7200))
        self.assertEqual(policy['max_in_flight'], 2)
        self.assertEqual(self.model.call_count, 2)
        hints = [hint for call in self.model.call_args_list
                 for hint in json.loads(call.args[0]['contents']).get('project_context', {}).get('glossary', [])]
        self.assertEqual([hint['target'] for hint in hints], ['旧渡船'])
        for call in self.model.call_args_list:
            self.assertEqual(json.loads(call.args[0]['contents'])['project_context']['setting'],
                             ['Use the original tone.'])
        self.check(run)

    def test_incomplete_single_target_can_be_derived_without_repeating_winners(self):
        self.approve()
        self.glossary(ferry='旧渡船', earned='旧术语')
        self.macro('Original character voice.')
        def omit_placeholder(payload, *_args, **_kwargs):
            response = self.respond(payload)
            for row in response['parsed']['translations']:
                if '$points' in row['translation']:
                    row['translation'] = '占位符丢失'
            return response

        self.model.side_effect = omit_placeholder
        _, incomplete = self.cli('sync-start')
        self.assertEqual(incomplete['status'], 'completed_with_errors', incomplete)
        run = incomplete['result']['run_id']
        _, blocked = self.cli('check', run)
        self.assertEqual(blocked['result']['check']['writeback_gate']['decision'], 'deny', blocked)

        self.model.reset_mock(side_effect=True)
        self.glossary(ferry='新渡船', earned='获得')
        self.macro('Latest character voice.')

        def return_term_as_id(payload, *_args, **_kwargs):
            answer = self.respond(payload)
            answer['parsed']['translations'].append({'id': 'earned', 'translation': 'GLOSSARY_LEAK'})
            answer['parsed']['translations'].append({'id': 'setting', 'translation': 'MACRO_LEAK'})
            return answer

        self.model.side_effect = return_term_as_id
        _, derived = self.cli('sync-derive', run)
        self.assertEqual(derived['status'], 'completed', derived)
        self.model.assert_called_once()
        prompt = json.loads(self.model.call_args.args[0]['contents'])
        self.assertEqual(len(prompt['expected_ids']), 1)
        self.assertEqual(len(prompt['targets']), 1)
        self.assertTrue(prompt['context'])
        self.assertTrue(all('occurrence_id' not in row for row in prompt['context']))
        self.assertEqual(prompt['project_context']['glossary'], [
            {'source': 'earned', 'target': '获得', 'kind': 'normalize'},
        ])
        self.assertEqual(prompt['project_context']['setting'], ['Latest character voice.'])
        child = derived['result']['run_id']
        child_store = SyncRunStore(self.root / 'logs/sync_runs', child)
        self.assertNotIn('earned', {row['item_id'] for row in child_store.list_item_results()})
        self.assertTrue(any(row['reused_from_run_id'] == run for row in child_store.list_item_results()))
        preview = self.check(child)
        _, applied = self.cli('apply', child)
        self.assertEqual(applied['status'], 'applied', applied)
        self.assertEqual(preview.read_bytes(), self.output.read_bytes())
        self.assertNotIn(b'GLOSSARY_LEAK', self.output.read_bytes())
        self.assertNotIn(b'MACRO_LEAK', self.output.read_bytes())

    def test_preflight_validates_macro_path_and_reports_whole_block_overflow(self):
        self.approve()
        _, absent = self.cli('translate-preflight', '--strategy', 'sync')
        self.assertEqual(absent['result']['macro_setting']['status'], 'unconfigured')
        with TemporaryDirectory() as outside:
            file = Path(outside) / 'outside.md'
            file.write_text('Foreign project settings.', encoding='utf-8')
            self.config['sync'] = {'macro_setting_file': str(file)}
            self.save_config()
            _, rejected = self.cli('translate-preflight', '--strategy', 'sync')
        report = rejected['result']['macro_setting']
        self.assertEqual((report['status'], report['estimated_units']), ('outside_project', 0))
        self.assertIn('SUGARCUBE_MACRO_SETTING_UNAVAILABLE', {r['code'] for r in rejected['result']['risks']})
        self.config['sync']['macro_setting_file'] = 'style.md'
        self.save_config()
        style = self.root / 'style.md'
        style.write_text('Use a measured tone. ' * 50, encoding='utf-8-sig')
        _, overflow = self.cli('translate-preflight', '--strategy', 'sync')
        report = overflow['result']['macro_setting']
        self.assertEqual((report['status'], report['estimated_units']), ('over_budget', 0))
        self.assertGreater(report['required_units_per_request'], 512)
        self.assertIn('SUGARCUBE_MACRO_SETTING_OVER_BUDGET', {r['code'] for r in overflow['result']['risks']})
        style.write_text('Use a measured tone.', encoding='utf-8-sig')
        self.glossary(ferry='渡船')
        _, fitted = self.cli('translate-preflight', '--strategy', 'sync')
        result = fitted['result']
        self.assertEqual(result['macro_setting']['status'], 'included')
        for key in ('estimated_units', 'cross_passage_rows_evicted', 'same_passage_rows_evicted'):
            self.assertEqual(result['priority_context'][key], result['glossary'][key] + result['macro_setting'][key])
        self.model.assert_not_called()

    def test_body_mismatch_reports_cross_passage_and_exclusive_branch_evidence(self):
        self._exercise_body_mismatch(near=False)

    def test_check_help_describes_advisory_similarity_reports(self):
        parser = batch.build_arg_parser()
        with redirect_stdout(StringIO()) as output, self.assertRaises(SystemExit) as status:
            parser.parse_args(['check', '--help'])
        self.assertEqual(status.exception.code, 0)
        self.assertIn('for review without blocking writeback', ' '.join(output.getvalue().split()))

    def test_similar_body_warnings_survive_sync_and_batch_check_without_blocking_apply(self):
        self._exercise_body_mismatch(near=True)

    def _exercise_body_mismatch(self, *, near):
        reason = 'quality.sugarcube.body_mismatch'
        shared = 'The evening ferry returns to this pier after the final bell.'
        shared_translation = '傍晚的渡船会在最后一遍钟声响过以后回到这座码头，准备接运返航的旅客。'
        key = 'The brass key opened the narrow cabinet beneath the clock.'
        diagram = 'An apprentice moved the drawing under the workshop lamp.'
        cargo = 'Dock workers checked the freight manifest before departure.'
        tide = 'The lookout measured the water level at the harbor entrance.'
        pump = 'The engineer shut the iron valve to drain the flooded pump chamber.'
        gauge = 'Rust hid the painted marks on the station pressure gauge.'
        crates = 'The clerk counted the empty crates stacked by the freight shed.'
        skiff = 'The night crew tied the mail skiff to the post beside the ramp.'
        lamp_label = 'Inspect the lantern'
        cargo_label = 'Count the cargo'
        branch_one = 'The captain locked the telescope inside the observatory cabinet.'
        branch_two = 'The navigator untied the supply boat and jumped onto the deck.'
        unrelated_one = 'The sparrows built their nest beneath the roof of the tavern.'
        unrelated_two = 'The baker mixed flour and sugar for the morning loaves.'
        variant_one = 'After the bell rings, the guide quietly opens the northern entrance.'
        variant_two = 'After the bell rings, the guide quietly opens the eastern entrance.'
        isolated_one = 'The gardeners tucked the winter seeds inside the greenhouse drawer.'
        isolated_two = 'A train crossed the bridge just as the town hall clock struck noon.'
        key_translation = '黄铜钥匙打开了钟架下方那只狭窄的柜子，里面整齐摆放着工坊的备用工具。'
        diagram_translation = '学徒把一份刚画好的施工图挪到工坊的台灯下，准备检查每个连接处的位置。'
        pump_translation = '工程师关紧沉重的铸铁阀门，准备排干泵房里不断淹过台阶的积水。'
        gauge_translation = '调压站压力表上的油漆刻度被一层厚厚的铁锈遮住，已经完全无法辨认。'
        crates_translation = pump_translation.replace('关紧', '关上') if near else pump_translation
        skiff_translation = gauge_translation.replace('遮住', '覆盖') if near else gauge_translation
        lamp_label_translation = '检查提灯'
        cargo_label_revision = '清点货物'
        branch_translation = '船长把那架测绘用的望远镜锁进了观测站的柜子，然后回到走廊里等候消息。'
        unrelated_translation = '他们按照约定把备用物品封在木箱里，仔细核对了箱盖上写下的交接日期。'
        variant_translation = '铃声响过以后，引路人静悄悄地打开了通往前方庭院的那道入口。'
        isolated_translation = '她把替换用的灯泡放在储藏柜的顶层，等太阳落山以后再去修理坏掉的壁灯。'
        pages = (
            ('Lantern Shop', f'{key}\n{diagram}\n{shared}\nStay here.\n{isolated_one}\n'
                             f'[[{lamp_label}->Trip Record]]'),
            ('Pump Station', f'{pump}\n{gauge}'),
            ('Wharf Office', f'{cargo}\n{tide}\n{crates}\n{skiff}\n{shared}\nWait here.\n{isolated_two}\n'
                             f'[[{cargo_label}->Trip Record]]'),
            ('Weather Gate', f'<<if $storm>>{branch_one}<<else>>{branch_two}<</if>>\n'
                             f'<<if $north>>{variant_one}<<else>>{variant_two}<</if>>'),
            ('Market Hall', f'<<if $morning>>{unrelated_one}<</if>><<if $evening>>{unrelated_two}<</if>>'),
        )
        extra = '\n'.join(f'<tw-passagedata pid="{pid}" name="{name}">{escape(prose)}</tw-passagedata>'
                          for pid, (name, prose) in enumerate(pages, 3)).encode()
        sample = self.original.replace(b'</tw-storydata>', extra + b'\n</tw-storydata>')
        self.source.write_bytes(sample)
        translations = {
            key: key_translation, cargo: key_translation, diagram: diagram_translation, tide: diagram_translation,
            pump: pump_translation, crates: crates_translation, gauge: gauge_translation, skiff: skiff_translation,
            lamp_label: lamp_label_translation, cargo_label: lamp_label_translation,
            shared: shared_translation, branch_one: branch_translation, branch_two: branch_translation,
            unrelated_one: unrelated_translation, unrelated_two: unrelated_translation,
            variant_one: variant_translation, variant_two: variant_translation,
            isolated_one: isolated_translation, isolated_two: isolated_translation,
            'Stay here.': '稍等。', 'Wait here.': '稍等。',
        }

        def translate(row):
            return translations.get(row['text'], row['text'])

        target_ids = {}

        def respond(payload, *_args, **_kwargs):
            targets = json.loads(payload['contents'])['targets']
            target_ids.update((row['text'], row['occurrence_id']) for row in targets)
            return {'parsed': {'translations': [
                {'id': row['occurrence_id'], 'translation': translate(row)} for row in reversed(targets)
            ]}}

        def check_report(target, count):
            _, checked = self.cli('check', target)
            check = checked['result']['check']
            self.assertEqual(check['writeback_gate']['decision'], 'allow', checked)
            self.assertEqual(check['quality_gate']['blocker_count'], 0, checked)
            raw = Path(checked['artifacts']['quality_findings']).read_text(encoding='utf-8')
            alerts = [row for line in raw.splitlines() if (row := json.loads(line))['reason_code'] == reason]
            self.assertEqual(len(alerts), count, alerts)
            self.assertTrue(all(row['disposition'] == 'warning' for row in alerts))
            return [(row, json.loads(row['evidence'])) for row in alerts]

        self.config['batch'] = {'quality_gate': {'rules': {reason: 'blocker'}}}
        self.save_config()
        self.model.side_effect = respond
        run = self.completed()
        alerts = check_report(run, 5)
        self.assertCountEqual([row['source'] for row, _ in alerts], [cargo, tide, crates, skiff, branch_two])
        sources = {cargo: 'Lantern Shop', tide: 'Lantern Shop', crates: 'Pump Station', skiff: 'Pump Station'}
        support = {cargo: tide, tide: cargo, crates: skiff, skiff: crates}
        for row, evidence in alerts:
            self.assertEqual(evidence['target']['item_id'], row['item_id'])
            self.assertNotEqual(evidence['matched']['item_id'], row['item_id'])
            if near and row['source'] in (crates, skiff):
                self.assertEqual(evidence['signal'], 'similar_cross_passage')
                self.assertEqual(evidence['matched']['passage'], 'Pump Station')
                self.assertIn(evidence['matched']['translation'], (pump_translation, gauge_translation))
                self.assertLess(evidence['similarity'], 1)
                self.assertEqual(evidence['supporting_match']['target_id'], target_ids[support[row['source']]])
            elif evidence['signal'] == 'adjacent_cross_passage':
                self.assertEqual(evidence['target']['passage'], 'Wharf Office')
                self.assertEqual(evidence['matched']['passage'], sources[row['source']])
                self.assertEqual(evidence['adjacent_match']['target_id'], target_ids[support[row['source']]])
            else:
                self.assertEqual(evidence['signal'], 'exclusive_branch')
                self.assertEqual(evidence['target']['passage'], 'Weather Gate')
                self.assertEqual(evidence['matched']['passage'], 'Weather Gate')
                self.assertEqual(evidence['target']['branch'][-1]['kind'], 'else')
                self.assertEqual(evidence['matched']['branch'][-1]['kind'], 'if')

        _, label_revision = self.cli('sugarcube-revise', run, '--candidate-id', target_ids[cargo_label],
                                     '--translated-text', cargo_label_revision)
        self.assertTrue(label_revision['ok'], label_revision)
        self.assertCountEqual(check_report(run, 5), alerts)

        body_revision = '码头工人核对了货单，准备起航。'
        _, revised = self.cli('sugarcube-revise', run, '--candidate-id', target_ids[cargo],
                              '--translated-text', body_revision)
        self.assertTrue(revised['ok'], revised)
        self.assertCountEqual(check_report(run, 3), [
            (row, evidence) for row, evidence in alerts if row['source'] in (crates, skiff, branch_two)
        ])
        with mock.patch('execution.sugarcube_product.sugarcube_body_mismatch.find_body_mismatches',
                        side_effect=AssertionError('advisories only run during check')):
            self.assertTrue(self.cli('apply', run)[1]['ok'])
        rendered = read_story(self.output.read_text(encoding='utf-8'))
        passages = {passage.attributes['name']: passage.raw for passage in rendered.passages}
        wharf = passages['Wharf Office']
        self.assertIn(body_revision, wharf)
        self.assertIn(f'[[&quot;{cargo_label_revision}&quot;-&gt;Trip Record]]', wharf)
        self.assertNotIn(lamp_label_translation, wharf)
        self.assertIn(f'[[&quot;{lamp_label_translation}&quot;-&gt;Trip Record]]', passages['Lantern Shop'])
        for translation in (pump_translation, gauge_translation):
            self.assertIn(translation, passages['Pump Station'])
        for translation in (crates_translation, skiff_translation):
            self.assertIn(translation, wharf)

        self.output = self.root / 'build' / 'mismatch-batch.html'
        self.config['sugarcube']['output_html'] = str(self.output)
        self.save_config()
        target = str(self.build_fake_batch(max_requests=30) / 'manifest.json')
        remote = FakeGeminiBatch()
        with mock.patch.object(batch, 'create_batch_client', return_value=remote):
            _, sent = self.cli('submit', target, '--part', '1')
            self.assertTrue(sent['ok'], sent)
            remote.complete(sent['result']['parts'][0]['job_name'], translate=translate)
            self.assertEqual(self.cli('download', target, '--part', '1')[1]['status'], 'complete')
        self.assertCountEqual(check_report(target, 5), alerts)
        self.assertTrue(self.cli('apply', target)[1]['ok'])
        self.assertEqual(self.source.read_bytes(), sample)

    def test_choice_label_paragraph_warns_or_blocks_without_flagging_legitimate_expansion(self):
        from quality_review.translation_quality import REASON_CHOICE_LABEL_PARAGRAPH

        self.source.write_bytes(self.original.replace(
            b'The ferry is ready to leave.', b'The ferry is ready to leave.\n[[Inspect the log-&gt;Trip Record]]', 1,
        ).replace(b'Ignore the ramp', b'View cargo status', 1))
        paragraph = '工作台旁的提灯照亮了装满零件的木箱，两名工匠放下手里的工具，把桌面上刚绘好的图纸推到门口以便大家一起核对。'
        expanded_label = '查看今晚所有货运泊位的待办工作清单以及主站仓库和各个中转仓库的同步进度与待交接事项'
        self.assertGreater(len(expanded_label), 40)
        replacements = {
            'Inspect the log': paragraph, 'View cargo status': expanded_label, 'The log is updated.': paragraph,
        }

        def respond(payload, *_args, **_kwargs):
            targets = json.loads(payload['contents'])['targets']
            return {'parsed': {'translations': [
                {'id': row['occurrence_id'], 'translation': replacements.get(row['text'], '译文 ' + row['text'])}
                for row in targets
            ]}}

        self.model.side_effect = respond
        run = self.completed()
        _, checked = self.cli('check', run)
        self.assertEqual(checked['result']['check']['writeback_gate']['decision'], 'allow', checked)
        findings = Path(checked['artifacts']['quality_findings']).read_text(encoding='utf-8').splitlines()
        reasons = [finding for raw in findings if (finding := json.loads(raw))['reason_code'] == REASON_CHOICE_LABEL_PARAGRAPH]
        self.assertEqual([(item['source'], item['disposition']) for item in reasons], [('Inspect the log', 'warning')])

        self.config['batch'] = {'quality_gate': {'rules': {'choice_label_paragraph': 'blocker'}}}
        self.save_config()
        _, blocked = self.cli('check', run)
        self.assertEqual(blocked['result']['check']['writeback_gate']['decision'], 'deny', blocked)
        self.assertEqual(blocked['result']['check']['quality_gate']['blocker_count'], 1)
        self.assertFalse(self.cli('apply', run, '--force')[1]['ok'])
        self.assertFalse(self.output.exists())

    def test_configured_quality_blockers_prevent_apply(self):
        self.config['batch'] = {'quality_gate': {'rules': {'ascii_ellipsis': 'blocker'}}}
        self.save_config()

        def with_ellipsis(payload, *_args, **_kwargs):
            response = self.respond(payload)
            for row in response['parsed']['translations']:
                row['translation'] = '等等... ' + row['translation']
            return response

        self.model.side_effect = with_ellipsis
        run = self.completed()
        _, checked = self.cli('check', run)
        check = checked['result']['check']
        self.assertEqual(check['writeback_gate']['decision'], 'deny', checked)
        self.assertGreater(check['quality_gate']['blocker_count'], 0)
        _, applied = self.cli('apply', run, '--force')
        self.assertNotEqual(applied['status'], 'applied', applied)
        self.assertFalse(self.output.exists())

    def test_glossary_blocker_allows_an_applied_mixed_language_target(self):
        self.source.write_bytes(self.original.replace(
            b'The ferry is ready to leave.', b'Your VIP card is ready.', 1,
        ))
        self.glossary(VIP='VIP会员')
        self.config['batch'] = {'quality_gate': {'rules': {'glossary_term_not_applied': 'blocker'}}}
        self.save_config()

        def with_vip_target(payload, *_args, **_kwargs):
            response = self.respond(payload)
            for row in response['parsed']['translations']:
                if 'Your VIP card is ready.' in row['translation']:
                    row['translation'] = '你的VIP会员卡已就绪。'
            return response

        self.model.side_effect = with_vip_target
        run = self.completed()
        preview = self.check(run)
        self.assertIn('你的VIP会员卡已就绪。', preview.read_text(encoding='utf-8'))
        _, applied = self.cli('apply', run)
        self.assertEqual(applied['status'], 'applied', applied)

    def test_glossary_blocker_denies_export_when_a_longer_source_overlaps_a_target(self):
        self._assert_glossary_blocker_denies_export(
            source='Artificial Intelligence and AI Lab.',
            translation='AI 和 AI Lab。',
            glossary={'normalize_map': {'Artificial Intelligence': 'AI', 'AI Lab': '人工智能实验室'}},
            expected={'source': 'AI Lab', 'target': '人工智能实验室'},
        )

    def test_glossary_blocker_prefers_exact_spelling_before_preserve_tiebreak(self):
        self._assert_glossary_blocker_denies_export(
            source='North Gate and north gate.',
            translation='North Gate 和 north gate。',
            glossary={'preserve_terms': ['North Gate'], 'normalize_map': {'north gate': '北门'}},
            expected={'source': 'north gate', 'target': '北门'},
        )

    def _assert_glossary_blocker_denies_export(self, *, source, translation, glossary, expected):
        self.source.write_bytes(self.original.replace(
            b'The ferry is ready to leave.', source.encode('utf-8'), 1,
        ))
        (self.root / 'glossary.json').write_text(json.dumps(glossary, ensure_ascii=False), encoding='utf-8')
        self.config['batch'] = {'quality_gate': {'rules': {'glossary_term_not_applied': 'blocker'}}}
        self.save_config()

        def with_residue(payload, *_args, **_kwargs):
            response = self.respond(payload)
            for row in response['parsed']['translations']:
                if source in row['translation']:
                    row['translation'] = translation
            return response

        self.model.side_effect = with_residue
        run = self.completed()
        _, checked = self.cli('check', run)
        self.assertEqual(checked['result']['check']['writeback_gate']['decision'], 'deny', checked)
        self.assertNotIn('preview_html', checked['artifacts'])
        findings = [
            json.loads(line) for line in
            Path(checked['artifacts']['quality_findings']).read_text(encoding='utf-8').splitlines()
        ]
        evidence = [json.loads(row['evidence']) for row in findings
                    if row['rule_id'] == 'glossary_term_not_applied']
        self.assertEqual(evidence, [expected])
        _, applied = self.cli('apply', run, '--force')
        self.assertNotEqual(applied['status'], 'applied', applied)
        self.assertFalse(self.output.exists())

    def test_spacing_rule_ignores_only_runtime_placeholder_names(self):
        self.config['batch'] = {'quality_gate': {'rules': {'cjk_latin_spacing': 'blocker'}}}
        self.save_config()

        def with_adjacent_latin(payload, *_args, **_kwargs):
            response = self.respond(payload)
            for row in response['parsed']['translations']:
                source = row['translation']
                if '$points points' in source:
                    row['translation'] = '本次得到$points分，?name。'
                elif 'The ramp comes loose.' in source:
                    row['translation'] = '坡道Sensor松动。'
            return response

        self.model.side_effect = with_adjacent_latin
        _, checked = self.cli('check', self.completed())
        findings = [
            json.loads(line) for line in
            Path(checked['artifacts']['quality_findings']).read_text(encoding='utf-8').splitlines()
        ]
        spacing = [
            json.loads(finding['evidence'])['token']
            for finding in findings if finding['rule_id'] == 'cjk_latin_spacing'
        ]
        self.assertEqual(spacing, ['Sensor'])
        self.assertEqual(checked['result']['check']['writeback_gate']['decision'], 'deny')
