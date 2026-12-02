"""Original short event through the public SugarCube CLI and durable artifacts."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import gemini_translate_batch as batch
import translator_runtime as runtime
from execution.sync_run_store import SyncRunStore


FIXTURE = Path(__file__).resolve().parents[1] / 'fixtures' / 'sugarcube_2373' / 'short_event.html'


class SugarCubeProductTests(unittest.TestCase):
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
        stack.enter_context(mock.patch.object(runtime, 'TRANSLATOR_CONFIG', str(self.config_file)))
        stack.enter_context(mock.patch.object(runtime, 'load_config'))
        stack.enter_context(mock.patch.object(runtime, '_require_gemini_api_key'))
        stack.enter_context(mock.patch.object(runtime, 'LOG_DIR', str(self.root / 'logs')))
        stack.enter_context(mock.patch.object(runtime, 'PROGRESS_LOG', str(self.root / 'logs/progress.json')))
        self.model = stack.enter_context(mock.patch('execution.sync_request.run_sync_request',
                                                    side_effect=self.respond))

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
        wanted = set(prompt['expected_ids'])
        return {'parsed': {'translations': [
            {'id': row['occurrence_id'], 'translation': '译文 ' + row['text']}
            for row in prompt['texts'] if row['occurrence_id'] in wanted
        ]}}

    def completed(self):
        self.approve()
        _, started = self.cli('sync-start')
        self.assertEqual(started['status'], 'completed', started)
        return started['result']['run_id']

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
        self.config['sugarcube']['request_grouping'] = 'scene'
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
        self.save_config()
        with mock.patch('execution.sugarcube_sync.build_sugarcube_request_preview') as replan:
            _, resumed = self.cli('sync-resume', run)
        replan.assert_not_called()
        self.assertEqual(resumed['status'], 'completed', resumed)
        self.assertEqual(self.model.call_count, 2)
        self.check(run)

    def test_incomplete_single_target_can_be_derived_without_repeating_winners(self):
        self.approve()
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
        self.model.side_effect = self.respond
        _, derived = self.cli('sync-derive', run)
        self.assertEqual(derived['status'], 'completed', derived)
        self.model.assert_called_once()
        prompt = json.loads(self.model.call_args.args[0]['contents'])
        self.assertEqual(len(prompt['expected_ids']), 1)
        self.assertGreater(len(prompt['texts']), 1)
        self.check(derived['result']['run_id'])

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
