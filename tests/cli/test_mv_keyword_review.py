"""Offline CLI dispatch tests for MV ``review-keywords`` (#736)."""
from __future__ import annotations

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from engine_adapters.coverage import digest_json
from foundation import cli_contract
import gemini_translate_batch as batch
from tests.support.mv_project import make_mv_project


def _sha256_tree(root: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for path in sorted(root.rglob('*')):
        if path.is_file():
            digests[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def _mv_locator(file_rel_path: str, json_path: list[object]) -> dict[str, object]:
    return {
        'engine': 'rpgmaker_mv',
        'schema_version': 1,
        'locator': {
            'file_rel_path': file_rel_path,
            'json_path': json_path,
        },
    }


def _response_row(key: str, payload: object, *, normalized: dict[str, object] | None = None) -> dict[str, object]:
    text = json.dumps(payload, ensure_ascii=False)
    row: dict[str, object] = {
        'key': key,
        'response': {'candidates': [{'content': {'parts': [{'text': text}]}}]},
    }
    if normalized is not None:
        row['normalized_response'] = normalized
    return row


class MvKeywordReviewCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.config_file, self.config, _positions = make_mv_project(self.root)
        self.config['sync'] = {'backend': 'openai_compatible', 'model': 'fixture-unused-model'}
        self.config_file.write_text(json.dumps(self.config, ensure_ascii=False, indent=2), encoding='utf-8')
        import translator_runtime as runtime
        saved_runtime = runtime.snapshot_runtime_config()
        self.stack.callback(runtime.apply_runtime_config, saved_runtime)
        self.stack.enter_context(mock.patch.object(batch.legacy, 'TRANSLATOR_CONFIG', str(self.config_file)))
        self.stack.enter_context(mock.patch.object(batch.legacy, 'CONFIG_FILE', str(self.root / 'no-api-keys.json')))
        self.stack.enter_context(
            mock.patch.object(batch, 'run_sync_request', side_effect=AssertionError('review-keywords must not call models'))
        )
        self.glossary_path = self.root / 'target' / 'glossary.json'
        self.glossary_path.write_text(
            json.dumps({'preserve_terms': [], 'normalize_map': {}, 'non_translatable_terms': []}),
            encoding='utf-8',
        )

    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = batch.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def _make_mv_chunks(self) -> list[dict[str, object]]:
        return [
            {
                'key': 'kw-001',
                'file_rel_path': 'data/Map001.json',
                'chunk_index': 1,
                'items': [
                    {
                        'id': 's1',
                        'file_rel_path': 'data/Map001.json',
                        'text': 'Bring the Copper Compass to Lantern Keep.',
                        'source_locator': _mv_locator('data/Map001.json', ['events', 1, 'pages', 0, 'list', 0, 'parameters', 0]),
                    },
                    {
                        'id': 's2',
                        'file_rel_path': 'data/Map001.json',
                        'text': r'Speak with \C[2]Warden Mara\C[0] inside.',
                        'source_locator': _mv_locator('data/Map001.json', ['events', 1, 'pages', 0, 'list', 1, 'parameters', 0]),
                    },
                ],
            },
            {
                'key': 'kw-002',
                'file_rel_path': 'data/Map002.json',
                'chunk_index': 2,
                'items': [
                    {
                        'id': 's3',
                        'file_rel_path': 'data/Map002.json',
                        'text': 'The Copper Compass glows near Lantern Keep.',
                        'source_locator': _mv_locator('data/Map002.json', ['events', 2, 'pages', 0, 'list', 0, 'parameters', 0]),
                    },
                ],
            },
            {
                'key': 'kw-003',
                'file_rel_path': 'data/Map002.json',
                'chunk_index': 3,
                'items': [
                    {
                        'id': 's4',
                        'file_rel_path': 'data/Map002.json',
                        'text': 'Return the Star Shard before nightfall.',
                        'source_locator': _mv_locator('data/Map002.json', ['events', 2, 'pages', 0, 'list', 1, 'parameters', 0]),
                    },
                ],
            },
        ]

    def _write_new_mv_package(self, name: str = 'mv_pkg_new') -> tuple[Path, Path, dict[str, object], list[dict[str, object]]]:
        pkg = self.root / name
        pkg.mkdir()
        chunks = self._make_mv_chunks()
        rows = [
            _response_row('kw-001', {
                'candidates': [
                    {
                        'source': 'Copper Compass',
                        'suggested_target': '铜罗盘',
                        'category': 'item',
                        'confidence': 0.9,
                        'evidence': 's1',
                        'source_item_ids': ['s1'],
                    },
                    {
                        'source': 'data/Map001.json',
                        'suggested_target': '地图文件',
                        'category': 'other',
                        'confidence': 0.8,
                        'evidence': 's1',
                        'source_item_ids': ['s1'],
                    },
                    {
                        'source': 'data/Map001.json: Copper Compass',
                        'suggested_target': '铜罗盘',
                        'category': 'item',
                        'confidence': 0.85,
                        'evidence': 's1',
                        'source_item_ids': ['s1'],
                    },
                    {
                        'source': 'Warden Mara',
                        'suggested_target': '守夜人玛拉',
                        'category': 'character',
                        'confidence': 0.92,
                        'evidence': 's2',
                        'source_item_ids': ['unknown-id'],
                    },
                ],
                'chunk_summary': 'Map001 提到铜罗盘与守夜人玛拉。',
                'summary_evidence_item_ids': ['s1', 's2'],
            }),
            _response_row('kw-002', {
                'candidates': [
                    {
                        'source': 'Copper Compass',
                        'suggested_target': '铜罗盘',
                        'category': 'item',
                        'confidence': 0.95,
                        'evidence': 's3',
                        'source_item_ids': ['s3'],
                    },
                    {
                        'source': 'data/Map001.json',
                        'suggested_target': '地图文件',
                        'category': 'other',
                        'confidence': 0.7,
                        'evidence': 's3',
                        'source_item_ids': ['s3'],
                    },
                ],
                'chunk_summary': 'Map002 再次提到铜罗盘。',
                'summary_evidence_item_ids': ['s3'],
            }),
            # kw-003 is unparseable envelope -> retry_needed_chunks == 1
            _response_row('kw-003', {'unexpected': 'shape'}),
        ]
        result_path = pkg / 'results.jsonl'
        result_path.write_text(
            '\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n',
            encoding='utf-8',
        )
        manifest = {
            'version': 2,
            'mode': batch.MANIFEST_MODE_KEYWORD_EXTRACTION,
            'execution': 'sync',
            'result_jsonl_path': str(result_path),
            'mv_preprocessing_identity': {'fixture': 'mv-new'},
            'sync_summary': {
                'whole_chunk_retry_requests': 1,
                'retry_reason_counts': {'response_json_invalid': 1},
            },
            'chunks': chunks,
        }
        manifest_path = pkg / 'manifest.json'
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        return pkg, manifest_path, manifest, rows

    def test_mv_cli_json_and_text_match_core_and_preserve_all_files(self) -> None:
        pkg, manifest_path, manifest, rows = self._write_new_mv_package()
        out_dir = self.root / 'review_out'
        pkg_before = _sha256_tree(pkg)
        source_before = _sha256_tree(self.root / 'source')
        config_before = self.config_file.read_bytes()
        glossary_before = self.glossary_path.read_bytes()

        # Direct core call for ground-truth comparison.
        loaded = {**manifest, '_manifest_path': str(manifest_path), '_package_dir': str(pkg)}
        core_cands, core_q, core_summaries, core_summary, _ = batch._collect_keyword_export_from_rows(
            loaded, rows, include_history=False
        )

        code, stdout, stderr = self._run_cli([
            'review-keywords', str(manifest_path),
            '--output-dir', str(out_dir),
            '--output', 'json', '--non-interactive', '--strict-exit-codes',
        ])
        self.assertEqual(code, 0, stderr or stdout)
        envelope = json.loads(stdout)
        self.assertTrue(envelope['ok'])
        self.assertEqual(envelope['command'], 'review-keywords')
        result = envelope['result']
        self.assertEqual(result['manifest_engine'], 'rpgmaker_mv')
        self.assertEqual(result['source_kind'], 'results_jsonl')

        # Exact parity with direct core call, distinguishing pre- and post-dedup.
        self.assertEqual(result['valid_candidates'], len(core_cands))
        self.assertEqual(result['valid_candidates_deduped'], len(core_cands))
        self.assertEqual(result['valid_candidates_raw'], core_summary['candidate_count_raw'])
        self.assertEqual(result['valid_candidates_raw'], 2)
        self.assertEqual(result['valid_candidates_deduped'], 1)

        self.assertEqual(result['quarantined_candidates'], len(core_q))
        self.assertEqual(result['quarantined_candidates_deduped'], len(core_q))
        self.assertEqual(result['quarantined_candidates_raw'], core_summary['quarantined_candidate_count_raw'])
        self.assertEqual(result['quarantined_candidates_raw'], 4)
        self.assertEqual(result['quarantined_candidates_deduped'], 3)

        self.assertEqual(result['chunk_summaries'], len(core_summaries))
        self.assertEqual(result['chunk_summaries'], 2)
        self.assertEqual(result['retry_needed_chunks'], 1)
        self.assertEqual(result['whole_chunk_retry_requests'], 1)
        self.assertEqual(result['summary']['parsed_chunks'], 2)
        self.assertEqual(result['summary']['expected_chunks'], 3)
        self.assertEqual(result['location_evidence']['valid_with_cited_locations'], 1)
        self.assertEqual(result['location_evidence']['valid_with_inferred_locations'], 0)
        self.assertEqual(result['location_evidence']['quarantined_with_locations'], 3)
        self.assertEqual(result['location_evidence']['chunk_summaries_with_locations'], 2)

        # Typed MV locators are preserved in JSONL and Markdown.
        valid_rows = [json.loads(line) for line in (out_dir / 'keyword_candidates.jsonl').read_text('utf-8').splitlines()]
        self.assertEqual(len(valid_rows[0]['source_locations']), 2)
        valid_md = (out_dir / 'keyword_candidates.md').read_text('utf-8')
        self.assertIn('Candidate count: 1 (deduped from 2 raw)', valid_md)
        self.assertIn('Quarantined candidates pending review: 3 (deduped from 4 raw)', valid_md)
        self.assertIn('data/Map001.json::["events",1,"pages",0,"list",0,"parameters",0]', valid_md)

        q_rows = {
            r['source']: r
            for r in (json.loads(line) for line in (out_dir / 'keyword_candidates_review.jsonl').read_text('utf-8').splitlines())
        }
        self.assertEqual(len(q_rows['Warden Mara']['suggested_locations']), 1)
        q_md = (out_dir / 'keyword_candidates_review.md').read_text('utf-8')
        self.assertIn('Quarantined count: 3 (deduped from 4 raw)', q_md)
        self.assertIn('Chunks needing retry: 1', q_md)
        self.assertIn('(suggested) data/Map001.json::["events",1,"pages",0,"list",1,"parameters",0]', q_md)

        # Text mode also reports matching counts.
        text_code, text_out, _text_err = self._run_cli(['review-keywords', str(manifest_path)])
        self.assertEqual(text_code, 0)
        self.assertIn('parsed=2/3 chunks', text_out)
        self.assertIn('valid=1 (raw=2)', text_out)
        self.assertIn('quarantined=3 (raw=4)', text_out)
        self.assertIn('retry_needed=1', text_out)
        self.assertIn('historical_retries=1', text_out)

        # Zero mutation across package, source, config, and glossary.
        self.assertEqual(_sha256_tree(pkg), pkg_before)
        self.assertEqual(_sha256_tree(self.root / 'source'), source_before)
        self.assertEqual(self.config_file.read_bytes(), config_before)
        self.assertEqual(self.glossary_path.read_bytes(), glossary_before)

    def test_mv_legacy_unindexed_keeps_empty_citations_and_records_inferred_locations(self) -> None:
        pkg = self.root / 'mv_pkg_legacy'
        pkg.mkdir()
        chunks = self._make_mv_chunks()[:1]
        legacy_payload = [
            {'source': 'Copper Compass', 'suggested_target': '铜罗盘', 'category': 'item', 'confidence': 0.9, 'evidence': 's1'},
            {'source': 'data/Map001.json', 'suggested_target': '地图文件', 'category': 'other', 'confidence': 0.8, 'evidence': 's1'},
        ]
        result_path = pkg / 'results.jsonl'
        result_path.write_text(json.dumps(_response_row('kw-001', legacy_payload), ensure_ascii=False) + '\n', encoding='utf-8')
        manifest_path = pkg / 'manifest.json'
        manifest_path.write_text(
            json.dumps({
                'version': 2,
                'mode': batch.MANIFEST_MODE_KEYWORD_EXTRACTION,
                'result_jsonl_path': str(result_path),
                'chunks': chunks,
            }, ensure_ascii=False),
            encoding='utf-8',
        )
        out_dir = self.root / 'legacy_review_out'
        code, stdout, stderr = self._run_cli([
            'review-keywords', str(manifest_path), '--output-dir', str(out_dir), '--output', 'json',
        ])
        self.assertEqual(code, 0, stderr or stdout)
        result = json.loads(stdout)['result']
        self.assertEqual(result['manifest_engine'], 'rpgmaker_mv')
        self.assertEqual(result['valid_candidates'], 1)
        self.assertEqual(result['quarantined_candidates'], 1)
        self.assertEqual(result['location_evidence']['valid_with_cited_locations'], 0)
        self.assertEqual(result['location_evidence']['valid_with_inferred_locations'], 1)
        rows = [json.loads(line) for line in (out_dir / 'keyword_candidates.jsonl').read_text('utf-8').splitlines()]
        self.assertEqual(rows[0]['source_item_ids'], [])
        self.assertEqual(rows[0]['inferred_source_item_ids'], ['s1'])
        self.assertEqual(len(rows[0]['inferred_source_locations']), 1)
        md = (out_dir / 'keyword_candidates.md').read_text('utf-8')
        self.assertIn('(inferred)', md)

    def test_mv_checkpoint_fallback_when_results_jsonl_missing(self) -> None:
        pkg = self.root / 'mv_pkg_ckpt'
        completed = pkg / 'keyword_checkpoint' / 'completed'
        completed.mkdir(parents=True)
        chunks = self._make_mv_chunks()[:2]
        row_payload = {
            'key': 'kw-001',
            'response': {'candidates': [{'content': {'parts': [{'text': json.dumps({
                'candidates': [{
                    'source': 'Copper Compass',
                    'suggested_target': '铜罗盘',
                    'category': 'item',
                    'confidence': 0.9,
                    'evidence': 's1',
                    'source_item_ids': ['s1'],
                }],
                'chunk_summary': '摘要1',
                'summary_evidence_item_ids': ['s1'],
            }, ensure_ascii=False)}]}}]},
        }
        payload = {'result': row_payload}
        (completed / '001.json').write_text(
            json.dumps({'payload': payload, 'sha256': digest_json(payload)}, ensure_ascii=False),
            encoding='utf-8',
        )
        manifest_path = pkg / 'manifest.json'
        manifest_path.write_text(
            json.dumps({
                'version': 2,
                'mode': batch.MANIFEST_MODE_KEYWORD_EXTRACTION,
                'execution': 'sync',
                'mv_preprocessing_identity': {'fixture': 'ckpt'},
                'chunks': chunks,
            }, ensure_ascii=False),
            encoding='utf-8',
        )
        before = _sha256_tree(pkg)
        code, stdout, stderr = self._run_cli(['review-keywords', str(manifest_path), '--output', 'json'])
        self.assertEqual(code, 0, stderr or stdout)
        result = json.loads(stdout)['result']
        self.assertEqual(result['source_kind'], 'checkpoint_completed')
        self.assertEqual(result['summary']['parsed_chunks'], 1)
        self.assertEqual(result['retry_needed_chunks'], 1)
        self.assertEqual(result['retry_needed_reason_counts'], {'missing_chunk_rows': 1})
        self.assertEqual(_sha256_tree(pkg), before)

    def test_wrong_engine_and_mode_mismatches_are_blocked(self) -> None:
        _pkg, mv_manifest_path, _m, _r = self._write_new_mv_package()

        # SugarCube project rejects review-keywords.
        sc_root = self.root / 'sc_proj'
        sc_root.mkdir()
        (sc_root / 'index.html').write_text('<html><tw-storydata></tw-storydata></html>', encoding='utf-8')
        sc_cfg = self.root / 'sc_config.json'
        sc_cfg.write_text(json.dumps({'engine': 'sugarcube', 'game_root': str(sc_root)}), encoding='utf-8')
        with mock.patch.object(batch.legacy, 'TRANSLATOR_CONFIG', str(sc_cfg)):
            code, stdout, _err = self._run_cli([
                'review-keywords', str(mv_manifest_path), '--output', 'json', '--strict-exit-codes',
            ])
        self.assertEqual(code, cli_contract.EXIT_BLOCKED)
        self.assertEqual(json.loads(stdout)['error']['code'], 'ENGINE_ROUTE_UNSUPPORTED')

        # MV project rejects Ren'Py keyword manifest.
        renpy_pkg = self.root / 'renpy_pkg'
        renpy_pkg.mkdir()
        renpy_results = renpy_pkg / 'results.jsonl'
        renpy_results.write_text(json.dumps(_response_row('r-1', {'candidates': [], 'chunk_summary': '', 'summary_evidence_item_ids': []})) + '\n', encoding='utf-8')
        renpy_manifest = renpy_pkg / 'manifest.json'
        renpy_manifest.write_text(json.dumps({
            'version': 2,
            'mode': batch.MANIFEST_MODE_KEYWORD_EXTRACTION,
            'result_jsonl_path': str(renpy_results),
            'chunks': [{'key': 'r-1', 'file_rel_path': 'script.rpy', 'items': [{'id': 'i1', 'text': 'Hello.'}]}],
        }), encoding='utf-8')
        code, stdout, _err = self._run_cli([
            'review-keywords', str(renpy_manifest), '--output', 'json', '--strict-exit-codes',
        ])
        self.assertEqual(code, cli_contract.EXIT_BLOCKED)
        self.assertEqual(json.loads(stdout)['error']['code'], 'ENGINE_MANIFEST_MISMATCH')

        # Ren'Py project rejects MV keyword manifest.
        renpy_cfg = self.root / 'renpy_config.json'
        renpy_cfg.write_text(json.dumps({'engine': 'renpy', 'game_root': str(self.root)}), encoding='utf-8')
        with mock.patch.object(batch.legacy, 'TRANSLATOR_CONFIG', str(renpy_cfg)):
            code, stdout, _err = self._run_cli([
                'review-keywords', str(mv_manifest_path), '--output', 'json', '--strict-exit-codes',
            ])
        self.assertEqual(code, cli_contract.EXIT_BLOCKED)
        self.assertEqual(json.loads(stdout)['error']['code'], 'ENGINE_MANIFEST_MISMATCH')

        # Translation manifest rejected with MANIFEST_MODE_MISMATCH.
        tx_manifest = self.root / 'tx_manifest.json'
        tx_manifest.write_text(json.dumps({'mode': 'translation', 'chunks': []}), encoding='utf-8')
        code, stdout, _err = self._run_cli(['review-keywords', str(tx_manifest), '--output', 'json'])
        self.assertEqual(json.loads(stdout)['error']['code'], 'MANIFEST_MODE_MISMATCH')

    def test_corrupted_inputs_return_structured_errors(self) -> None:
        # Invalid JSON manifest.
        bad_json = self.root / 'bad_manifest.json'
        bad_json.write_text('{broken', encoding='utf-8')
        _c, out, _e = self._run_cli(['review-keywords', str(bad_json), '--output', 'json'])
        self.assertEqual(json.loads(out)['error']['code'], 'INVALID_MANIFEST_JSON')

        # Malformed chunks.
        bad_chunks = self.root / 'bad_chunks_pkg'
        bad_chunks.mkdir()
        (bad_chunks / 'results.jsonl').write_text(json.dumps({'key': 'k'}) + '\n', encoding='utf-8')
        bad_chunks_manifest = bad_chunks / 'manifest.json'
        bad_chunks_manifest.write_text(json.dumps({
            'mode': batch.MANIFEST_MODE_KEYWORD_EXTRACTION,
            'mv_preprocessing_identity': {'fixture': 'bad'},
            'chunks': [{'not_key': 1}],
        }), encoding='utf-8')
        _c, out, _e = self._run_cli(['review-keywords', str(bad_chunks_manifest), '--output', 'json'])
        self.assertEqual(json.loads(out)['error']['code'], 'INVALID_KEYWORD_MANIFEST')

        # Invalid UTF-8 results.jsonl.
        bad_utf8 = self.root / 'bad_utf8_pkg'
        bad_utf8.mkdir()
        (bad_utf8 / 'results.jsonl').write_bytes(b'\xff\xfe\xfd')
        bad_utf8_manifest = bad_utf8 / 'manifest.json'
        bad_utf8_manifest.write_text(json.dumps({
            'mode': batch.MANIFEST_MODE_KEYWORD_EXTRACTION,
            'mv_preprocessing_identity': {'fixture': 'utf8'},
            'chunks': self._make_mv_chunks()[:1],
        }), encoding='utf-8')
        _c, out, _e = self._run_cli(['review-keywords', str(bad_utf8_manifest), '--output', 'json'])
        self.assertEqual(json.loads(out)['error']['code'], 'CORRUPT_KEYWORD_RESULTS')

        # All-corrupt/non-object JSONL lines.
        all_bad = self.root / 'all_bad_pkg'
        all_bad.mkdir()
        (all_bad / 'results.jsonl').write_text('[]\n123\n{broken\n', encoding='utf-8')
        all_bad_manifest = all_bad / 'manifest.json'
        all_bad_manifest.write_text(json.dumps({
            'mode': batch.MANIFEST_MODE_KEYWORD_EXTRACTION,
            'mv_preprocessing_identity': {'fixture': 'allbad'},
            'chunks': self._make_mv_chunks()[:1],
        }), encoding='utf-8')
        _c, out, _e = self._run_cli(['review-keywords', str(all_bad_manifest), '--output', 'json'])
        self.assertEqual(json.loads(out)['error']['code'], 'CORRUPT_KEYWORD_RESULTS')

        # Partially corrupt JSONL still parses valid rows and counts errors + retries.
        partial = self.root / 'partial_pkg'
        partial.mkdir()
        valid_line = json.dumps(_response_row('kw-001', {
            'candidates': [{
                'source': 'Copper Compass',
                'suggested_target': '铜罗盘',
                'category': 'item',
                'confidence': 0.9,
                'evidence': 's1',
                'source_item_ids': ['s1'],
            }],
            'chunk_summary': 'ok',
            'summary_evidence_item_ids': ['s1'],
        }), ensure_ascii=False)
        (partial / 'results.jsonl').write_text(valid_line + '\n{broken\n[]\n', encoding='utf-8')
        partial_manifest = partial / 'manifest.json'
        partial_manifest.write_text(json.dumps({
            'mode': batch.MANIFEST_MODE_KEYWORD_EXTRACTION,
            'mv_preprocessing_identity': {'fixture': 'partial'},
            'chunks': self._make_mv_chunks()[:2],
        }), encoding='utf-8')
        code, out, _e = self._run_cli(['review-keywords', str(partial_manifest), '--output', 'json'])
        self.assertEqual(code, 0)
        res = json.loads(out)['result']
        self.assertEqual(res['summary']['parsed_chunks'], 1)
        self.assertEqual(res['summary']['chunk_row_errors'], 2)
        self.assertEqual(res['retry_needed_chunks'], 1)

        # Corrupted checkpoint checksum.
        bad_ckpt = self.root / 'bad_ckpt_pkg'
        completed = bad_ckpt / 'keyword_checkpoint' / 'completed'
        completed.mkdir(parents=True)
        (completed / '001.json').write_text(
            json.dumps({'payload': {'result': {'key': 'kw-001'}}, 'sha256': '0' * 64}),
            encoding='utf-8',
        )
        bad_ckpt_manifest = bad_ckpt / 'manifest.json'
        bad_ckpt_manifest.write_text(json.dumps({
            'mode': batch.MANIFEST_MODE_KEYWORD_EXTRACTION,
            'mv_preprocessing_identity': {'fixture': 'badckpt'},
            'chunks': self._make_mv_chunks()[:1],
        }), encoding='utf-8')
        _c, out, _e = self._run_cli(['review-keywords', str(bad_ckpt_manifest), '--output', 'json'])
        self.assertEqual(json.loads(out)['error']['code'], 'CORRUPT_KEYWORD_RESULTS')

        # Missing results and checkpoint.
        missing = self.root / 'missing_pkg'
        missing.mkdir()
        missing_manifest = missing / 'manifest.json'
        missing_manifest.write_text(json.dumps({
            'mode': batch.MANIFEST_MODE_KEYWORD_EXTRACTION,
            'mv_preprocessing_identity': {'fixture': 'missing'},
            'chunks': self._make_mv_chunks()[:1],
        }), encoding='utf-8')
        _c, out, _e = self._run_cli(['review-keywords', str(missing_manifest), '--output', 'json'])
        self.assertEqual(json.loads(out)['error']['code'], 'KEYWORD_RESULTS_NOT_FOUND')

    def test_output_path_conflicts_are_rejected_without_side_effects(self) -> None:
        pkg, manifest_path, _m, _r = self._write_new_mv_package()

        # Same dir as package.
        code, out, _e = self._run_cli([
            'review-keywords', str(manifest_path), '--output-dir', str(pkg),
            '--output', 'json', '--strict-exit-codes',
        ])
        self.assertEqual(code, cli_contract.EXIT_USAGE)
        self.assertEqual(json.loads(out)['error']['code'], 'KEYWORD_REVIEW_PATH_CONFLICT')

        # Subdir inside package must not be created.
        sub_dir = pkg / 'nested_review'
        code, out, _e = self._run_cli([
            'review-keywords', str(manifest_path), '--output-dir', str(sub_dir),
            '--output', 'json', '--strict-exit-codes',
        ])
        self.assertEqual(code, cli_contract.EXIT_USAGE)
        self.assertEqual(json.loads(out)['error']['code'], 'KEYWORD_REVIEW_PATH_CONFLICT')
        self.assertFalse(sub_dir.exists())

        # Existing file passed as --output-dir.
        existing_file = self.root / 'not_a_dir.txt'
        existing_file.write_text('keep', encoding='utf-8')
        code, out, _e = self._run_cli([
            'review-keywords', str(manifest_path), '--output-dir', str(existing_file),
            '--output', 'json', '--strict-exit-codes',
        ])
        self.assertEqual(code, cli_contract.EXIT_USAGE)
        self.assertEqual(json.loads(out)['error']['code'], 'KEYWORD_REVIEW_PATH_CONFLICT')

        # Existing report file inside --output-dir must not be overwritten.
        occupied = self.root / 'occupied_out'
        occupied.mkdir()
        sentinel = occupied / 'keyword_candidates.jsonl'
        sentinel.write_text('do-not-overwrite', encoding='utf-8')
        code, out, _e = self._run_cli([
            'review-keywords', str(manifest_path), '--output-dir', str(occupied),
            '--output', 'json', '--strict-exit-codes',
        ])
        self.assertEqual(code, cli_contract.EXIT_USAGE)
        self.assertEqual(json.loads(out)['error']['code'], 'KEYWORD_REVIEW_PATH_CONFLICT')
        self.assertEqual(sentinel.read_text(encoding='utf-8'), 'do-not-overwrite')

        # Inside MV source_root.
        in_source = self.root / 'source' / 'review_here'
        code, out, _e = self._run_cli([
            'review-keywords', str(manifest_path), '--output-dir', str(in_source),
            '--output', 'json', '--strict-exit-codes',
        ])
        self.assertEqual(code, cli_contract.EXIT_USAGE)
        self.assertEqual(json.loads(out)['error']['code'], 'KEYWORD_REVIEW_PATH_CONFLICT')
        self.assertFalse(in_source.exists())

        # --output-file colliding with manifest or review report file.
        code, out, _e = self._run_cli([
            'review-keywords', str(manifest_path),
            '--output', 'json', '--output-file', str(manifest_path), '--strict-exit-codes',
        ])
        self.assertEqual(code, cli_contract.EXIT_USAGE)
        self.assertEqual(json.loads(out)['error']['code'], 'OUTPUT_FILE_PATH_CONFLICT')

        fresh_out = self.root / 'fresh_review'
        code, out, _e = self._run_cli([
            'review-keywords', str(manifest_path),
            '--output-dir', str(fresh_out),
            '--output', 'json',
            '--output-file', str(fresh_out / 'keyword_candidates.jsonl'),
            '--strict-exit-codes',
        ])
        self.assertEqual(code, cli_contract.EXIT_USAGE)
        self.assertEqual(json.loads(out)['error']['code'], 'OUTPUT_FILE_PATH_CONFLICT')


if __name__ == '__main__':
    unittest.main()
