"""MV product gates, settings and late-result rejection using original material."""
from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tests.support import gui_test_support
from tests.support.mv_project import make_mv_project, add_mv_display_material

try:
    from PySide6.QtWidgets import QApplication
    from gui_qt.app import MainWindow
    from gui_qt.project_state import ProjectState
    from gui_qt.reports.doctor_report import summarize_doctor_report
    from gui_qt.reports.readiness_display import count_line
    from gui_qt.settings.project_page import ProjectSettingsPage
    from gui_qt.settings.settings_schema import ADVANCED_SETTING_FIELD_BY_KEY, normalize_for_write, set_nested_value, validate_value
    from gui_qt.work_modes import WorkMode
    from gui_qt import diagnostics_context
    from tests.gui.reports import test_gui_readiness_summary as readiness_tests
except ImportError as exc:
    MainWindow, IMPORT_ERROR = None, exc
else:
    IMPORT_ERROR = None


@gui_test_support.skip_unless_gui(MainWindow is None, IMPORT_ERROR)
class GuiMvSyncTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.config_file, self.config, _positions = make_mv_project(self.root)
        import translator_runtime as runtime
        saved = runtime.snapshot_runtime_config()
        self.stack.callback(runtime.apply_runtime_config, saved)
        state = ProjectState()
        state.config_path = self.config_file
        state.api_keys_path = self.root / 'no-real-credentials.json'
        state._game_root = self.root / 'target'
        state.get_api_key_status = lambda **_kwargs: (1, 'original-fixture')
        self.window = MainWindow(project_state=state, bootstrap_config=self.config)
        self.addCleanup(self.close_window)
        self.doctor = readiness_tests.HeldDoctorCli(self.window)
        self.doctor.install(self)
        self.window._snapshot_runtime_config_for_job = lambda **_kwargs: None

    def close_window(self):
        gui_test_support.close_main_window(self.window)
        self.window.deleteLater()

    def test_missing_engine_auto_detects_mv_and_offers_project_preparation(self):
        self.config.pop('engine')
        self.config.pop('rpgmaker_mv')
        self.config_file.write_text(json.dumps(self.config), encoding='utf-8')
        before = self.config_file.read_bytes()
        self.window._context_library_config_snapshot = self.config
        envelope, logs, exit_code = readiness_tests.run_doctor_cli(self.window.state)
        self.assertEqual(exit_code, 0, envelope)
        self.assertTrue(envelope['ok'], envelope)
        report = envelope['result']
        summary = summarize_doctor_report(report)
        self.assertEqual(summary.status, 'warning')
        self.assertEqual(report['mode'], 'mv_setup_required')
        self.assertIn('MV', summary.heading)
        self.assertIn('完整游戏', '\n'.join(summary.facts))
        from gui_qt.reports.doctor_report import summarize_doctor_output
        self.assertEqual(summarize_doctor_output(logs, exit_code=0), summary)
        self.assertFalse(self.window._engine_allows_renpy_prepare())
        for mode in (WorkMode.BATCH_TRANSLATION, WorkMode.SYNC_TRANSLATION,
                     WorkMode.BOOTSTRAP_SOURCE_INDEX):
            self.assertFalse(self.window._engine_allows_work_mode(mode))
        self.window._sync_bootstrap_prep_button_chrome()
        self.assertTrue(self.window.bootstrap_work_btn.isEnabled())
        self.assertEqual(self.window.bootstrap_work_btn.text(), '准备 MV 项目')
        self.window._on_run_doctor()
        self.doctor.finish(report)
        self.assertIn('已识别 RPG Maker MV', self.window.doctor_status_label.text())
        self.assertIn('待译：未知', self.window.doctor_facts_label.text())
        self.assertNotIn('生成翻译模板', self.window.doctor_facts_label.text())
        self.assertFalse(self.window._doctor_settings_buttons['mv_project'].isHidden())
        self.assertTrue(self.window.doctor_coverage_action_row.isHidden())
        self.assertFalse(self.window._doctor_allows_translate_action())
        with mock.patch('gui_qt.dialogs.mv_project_setup_dialog.MvProjectSetupDialog') as dialog, \
                mock.patch.object(self.window, '_confirm_unsaved_config_before_workflow', return_value=True):
            dialog.return_value.exec.return_value = 0
            self.window._doctor_settings_buttons['mv_project'].click()
        dialog.assert_called_once()
        self.assertEqual(self.config_file.read_bytes(), before)

    def test_mv_setup_saves_material_choices_and_runs_only_doctor(self):
        from engine_adapters.project_setup import build_mv_setup_config
        candidate = build_mv_setup_config(self.config, self.config_file,
            target_root=self.config['game_root'], source_root=self.config['rpgmaker_mv']['source_root'],
            support_window_file=self.config['rpgmaker_mv']['support_window_file'])
        before = {path: path.read_bytes() for path in (self.root / 'target/data').glob('*.json')}
        with mock.patch('gui_qt.dialogs.mv_project_setup_dialog.MvProjectSetupDialog') as dialog, \
                mock.patch.object(self.window, '_confirm_unsaved_config_before_workflow', return_value=True):
            dialog.return_value.exec.return_value = 1
            dialog.return_value.result_config.return_value = candidate
            self.window._on_bootstrap_work()
        self.assertTrue(self.doctor.active)
        self.assertEqual(self.doctor.args[1][0], 'doctor')
        self.assertEqual(self.window._current_work_mode(), WorkMode.SYNC_TRANSLATION)
        saved = json.loads(self.config_file.read_text(encoding='utf-8'))
        self.assertEqual(saved['engine'], 'rpgmaker_mv')
        self.assertEqual(saved.get('include_files'), self.config.get('include_files'))
        self.assertEqual(saved['rpgmaker_mv'], candidate['rpgmaker_mv'])
        self.assertEqual(before, {path: path.read_bytes() for path in before})

    def test_mv_settings_round_trip_and_unsupported_modes_cannot_start(self):
        page = ProjectSettingsPage()
        self.addCleanup(page.widget.deleteLater)
        page.load({'engine': 'rpgmaker_mv', 'mv_source_root': 'original/www',
                   'mv_support_window_file': 'approved.json', 'mv_occurrence_scope_file': 'pilot.json',
                   'mv_reuse_duplicate_events': True,
                   'mv_display_fields': ['system_terms', 'map_display_name']})
        values = page.collect()
        self.assertEqual(values['engine'], 'rpgmaker_mv')
        self.assertEqual(values['mv_source_root'], 'original/www')
        self.assertEqual(values['mv_support_window_file'], 'approved.json')
        self.assertEqual(values['mv_occurrence_scope_file'], 'pilot.json')
        self.assertTrue(values['mv_reuse_duplicate_events'])
        self.assertIn('mv_reviewed_history_file', values)
        self.assertEqual(values['mv_display_fields'], 'system_terms\nmap_display_name')
        field = ADVANCED_SETTING_FIELD_BY_KEY['mv_display_fields']
        configured = {}
        set_nested_value(configured, field.path, normalize_for_write(field, values['mv_display_fields']))
        self.assertEqual(configured['rpgmaker_mv']['display_fields'], ['map_display_name', 'system_terms'])
        self.assertTrue(validate_value(field, 'database'))
        self.assertTrue(validate_value(field, 'system_terms\nsystem_terms'))
        self.assertTrue(self.window._engine_allows_work_mode(WorkMode.SYNC_TRANSLATION))
        self.assertTrue(self.window._engine_allows_work_mode(WorkMode.BATCH_TRANSLATION))
        for mode in (WorkMode.KEYWORD_EXTRACTION, WorkMode.REVISION):
            self.assertFalse(self.window._engine_allows_work_mode(mode))
        self.window._set_work_mode(WorkMode.KEYWORD_EXTRACTION, refresh_manifest_writeback=False)
        self.assertFalse(self.window.translate_btn.isEnabled())
        self.assertIn('外部工作包、订正', self.window.work_mode_hint_label.text())
        self.assertFalse(self.window._resume_task_available()[0])
        self.window._sync_bootstrap_prep_button_chrome()
        self.assertTrue(self.window.bootstrap_work_btn.isEnabled())
        self.assertEqual(self.window.bootstrap_work_btn.text(), '准备 MV 项目')

    def test_display_selection_change_rejects_late_doctor_and_uses_shared_counts(self):
        add_mv_display_material(self.root)
        self.window._on_run_doctor()
        worker = self.doctor
        self.config['rpgmaker_mv']['display_fields'] = ['system_terms', 'map_display_name']
        self.config_file.write_text(json.dumps(self.config), encoding='utf-8')
        report = {'mode': 'mv_narrative', 'layout_status': 'ready', 'tl_exists': True,
                  'counts': {'json_files': 7}, 'pending_task_count': 14, 'pending_file_count': 3,
                  'engine_status': {'engine': 'rpgmaker_mv', 'status': 'ready', 'issues': []}}
        worker.finish(report)
        self.assertIsNone(self.window._readiness_doctor_report)
        from execution.mv_sync import build_snapshot
        snapshot = build_snapshot(self.config, self.config_file, require_review=False)
        self.assertEqual(snapshot.pending_task_count, 25)
        self.assertTrue(snapshot.review_error)
        self.window._on_run_doctor()
        report['pending_task_count'] = snapshot.pending_task_count
        report['layout_status'] = 'failed'
        report['engine_status'].update(status='blocked', issues=[{'message': snapshot.review_error}])
        self.doctor.finish(report)
        self.assertIn('待译：25', self.window.doctor_facts_label.text())

    def test_material_edit_rejects_late_doctor_and_invalidates_display(self):
        report = {'mode': 'mv_narrative', 'layout_status': 'ready', 'tl_exists': True,
                  'counts': {'json_files': 4}, 'pending_task_count': 14, 'pending_file_count': 3,
                  'engine_status': {'engine': 'rpgmaker_mv', 'status': 'ready', 'issues': []}}
        self.window._on_run_doctor()
        worker = self.doctor
        path = self.root / 'source/data/Map001.json'
        path.write_bytes(path.read_bytes() + b' ')
        worker.finish(report)
        self.assertIsNone(self.window._readiness_doctor_report)
        self.assertFalse(self.window._doctor_check_completed)
        self.window._on_run_doctor()
        self.doctor.finish(report)
        self.assertIsNotNone(self.window._readiness_doctor_report)
        self.assertIn('待译：14', self.window.doctor_facts_label.text())
        window_file = self.root / 'approved-window.json'
        content = json.loads(window_file.read_text())
        content['message_styles'] = False
        window_file.write_text(json.dumps(content), encoding='utf-8')
        self.window._sync_readiness_display()
        self.assertIsNone(self.window._readiness_doctor_report)
        self.assertNotIn('待译：14', self.window.doctor_facts_label.text())

    def test_mv_batch_diagnostics_use_the_actual_manifest_and_hide_renpy_export(self):
        path = str(self.root / 'original-batch/manifest.json')
        manifest = {'mode': 'translation', 'translation_plan': {'execution_strategy': 'gemini_batch'},
                    'last_check_summary': {'writeback_gate': {'decision': 'allow'}}}
        commands = diagnostics_context.build_cli_commands(
            python_exe='python', batch_script_path='batch.py', manifest_path=path,
            manifest=manifest, engine='rpgmaker_mv')
        text = '\n'.join(row.command for row in commands)
        for command in ('submit', 'status', 'download', 'check', 'apply'):
            self.assertIn(command + ' ' + path, text)
        self.assertNotIn('--export-only', text)
        self.assertNotIn('<EXPORT_ROOT>', text)
        self.window._set_work_mode(WorkMode.BATCH_TRANSLATION, refresh_manifest_writeback=False)
        self.window._update_writeback_action_buttons(self.window._current_writeback_summary(), running=False)
        self.assertTrue(self.window.export_writeback_btn.isHidden())

    def test_mv_batch_default_drives_doctor_and_gui_context_bootstrap(self):
        from providers.model_routing_migration import preview_migration
        from gui_qt.workers.context_library_worker import collect_context_library_status
        self.config['batch'] = {'model': 'gemini-3.1-flash-lite', 'rag': {'enabled': True},
                                'source_index': {'enabled': True}}
        self.config = preview_migration(self.config).config
        self.config['model_routing']['defaults'].update(primary_profile_id='legacy-batch', execution_strategy='gemini_batch')
        self.config_file.write_text(json.dumps(self.config), encoding='utf-8')
        self.window._context_library_config_snapshot = self.config
        result = collect_context_library_status(str(self.root / 'target'), self.config,
                                                config_file=str(self.config_file))
        self.assertFalse(result.error, result.error)
        self.assertTrue(result.context_flags['mv_batch_context'])
        self.assertTrue(result.context_flags['rag_enabled'])
        self.assertTrue(result.context_flags['source_index_enabled'])
        self.assertEqual(result.status['mv_preparation']['execution_strategy'], 'gemini_batch')
        envelope, _, exit_code = readiness_tests.run_doctor_cli(self.window.state)
        self.assertEqual(exit_code, 0, envelope)
        report = envelope['result']
        self.assertEqual(report['workflow_state'], 'start_pending_batch')
        self.assertEqual(report['engine_status']['execution_strategy'], 'gemini_batch')
        self.window._confirm_unsaved_config_before_workflow = lambda: True
        with mock.patch.object(self.window, '_start_cli_command', return_value=True) as start:
            self.assertTrue(self.window._start_bootstrap_task('source_index'))
        self.assertIn('--strategy', start.call_args.args[2])
        self.assertIn('gemini_batch', start.call_args.args[2])

    def test_mv_diagnostics_only_advertise_supported_routes_and_unknown_is_not_zero(self):
        context = diagnostics_context.sync_diagnostics_context(
            sync_script_path='legacy.py', batch_script_path='batch.py', engine='rpgmaker_mv')
        commands = '\n'.join(command.command for command in context.commands)
        self.assertIn('sync-start', commands)
        self.assertIn('coverage-status', commands)
        self.assertIn('--export-dir', commands)
        self.assertIn('sync-keywords', commands)
        self.assertIn('bootstrap-source-index', commands)
        self.assertIn('bootstrap-rag', commands)
        self.assertIn('--retry-unknown-embedding', commands)
        self.assertIn('--client-token', commands)
        self.assertIn('同步翻译·从已保存的计划继续', [c.label for c in context.commands])
        self.assertNotIn('legacy.py', commands)
        self.assertNotIn('work-export', commands)
        report = {'mode': 'mv_narrative', 'counts': {'json_files': None},
                  'engine_status': {'engine': 'rpgmaker_mv', 'status': 'blocked', 'issues': [
                      {'message': 'Original fixture: material unreadable'}]}}
        self.assertEqual(summarize_doctor_report(report).status, 'blocked')
        self.assertIn('待译：未知', count_line(report))
        self.assertNotIn('待译：0', count_line(report))

    def test_missing_coverage_review_is_actionable_and_keeps_translation_blocked(self):
        from engine_adapters.coverage import default_coverage_review_path

        Path(default_coverage_review_path(self.config['game_root'])).unlink()
        envelope, _, exit_code = readiness_tests.run_doctor_cli(self.window.state)
        self.assertEqual(exit_code, 0, envelope)
        self.assertTrue(envelope['ok'], envelope)
        report = envelope['result']
        self.window._on_run_doctor()
        self.doctor.finish(report)
        self.assertIn('待覆盖核对', self.window.doctor_status_label.text())
        primary = self.window.doctor_message_label.text() + self.window.doctor_facts_label.text()
        self.assertIn('文本扫描已完成', primary)
        self.assertIn('导出覆盖材料', primary)
        self.assertIn('待译：14', primary)
        self.assertNotIn('Could not read', primary)
        self.assertNotIn('No such file', primary)
        self.assertIn('No such file', self.window.doctor_details_label.text())
        self.assertFalse(self.window._doctor_allows_translate_action())
        self.assertTrue(self.window.coverage_export_btn.isEnabled())
        self.assertTrue(self.window.coverage_import_btn.isEnabled())
        layout = self.window.doctor_coverage_action_row.parentWidget().layout()
        self.assertLess(layout.indexOf(self.window.doctor_coverage_action_row),
                        layout.indexOf(self.window.doctor_details_toggle))

    def test_reviewed_narrative_scope_keeps_unsupported_gaps_visible(self):
        report = {'mode': 'mv_narrative', 'counts': {'json_files': 205},
            'pending_task_count': 27212, 'pending_file_count': 165,
            'coverage': {'unsupported_count': 21956},
            'engine_status': {'engine': 'rpgmaker_mv', 'status': 'ready', 'issues': []}}
        summary = summarize_doctor_report(report)
        from gui_qt.reports.readiness_display import doctor_overview
        overview = doctor_overview(summary, report, completed=True)
        self.assertEqual(summary.status, 'warning')
        self.assertIn('已审阅文本范围', overview.message)
        self.assertIn('21956', '\n'.join(overview.attention))
        self.assertIn('不计入待译', '\n'.join(overview.attention))

    def test_mv_context_worker_uses_source_status_and_project_switch_rejects_late_result(self):
        from gui_qt.workers.context_library_worker import collect_context_library_status
        self.config.pop('engine')
        self.config['sync']['source_index']['enabled'] = True
        self.config_file.write_text(json.dumps(self.config), encoding='utf-8')
        with mock.patch('gemini_translate_batch.compute_current_project_analysis_fingerprint') as renpy_scan:
            result = collect_context_library_status(str(self.root / 'target'), self.config, config_file=str(self.config_file))
        renpy_scan.assert_not_called()
        self.assertFalse(result.error, result.error)
        self.assertEqual(result.status['mv_preparation']['source_index']['status'], 'missing')
        self.assertEqual(result.status['overall_status'], 'unsupported')
        self.assertTrue(self.window._engine_allows_work_mode(WorkMode.SYNC_KEYWORD_EXTRACTION))
        self.assertTrue(self.window._engine_allows_work_mode(WorkMode.BOOTSTRAP_SOURCE_INDEX))
        self.assertFalse(self.window._engine_allows_renpy_prepare())
        from gui_qt.runtime.operation_identity import context_library_config_digest
        before = result.config_digest
        from execution.mv_preprocessing import store_paths
        metadata = store_paths(self.config, self.config_file)['source'] / 'source_metadata.json'
        metadata.parent.mkdir(parents=True, exist_ok=True)
        metadata.write_text('{"mv_preparation":{"status":"building"}}', encoding='utf-8')
        after = context_library_config_digest(self.config, context_flags=result.context_flags,
                                             config_file=str(self.config_file))
        self.assertNotEqual(before, after)
        other = self.root / 'other-project'
        other.mkdir()
        other_file, other_config, _ = make_mv_project(other)
        self.window.state.config_path = other_file
        self.window.state._game_root = other / 'target'
        self.window._context_library_config_snapshot = other_config
        self.window._context_library_status_cache = None
        with mock.patch('gui_qt.app.QTimer.singleShot'), mock.patch.object(self.window, '_render_context_library_panel') as render:
            self.window._on_context_library_status_ready(result)
        render.assert_not_called()
        self.assertIsNone(self.window._context_library_status_cache)

    def test_mv_bootstrap_buttons_use_sync_switches_and_the_same_cli(self):
        self.config['batch'] = {'rag': {'enabled': False}, 'source_index': {'enabled': False}}
        self.config['sync']['rag'] = {'enabled': True}
        self.config['sync']['source_index']['enabled'] = True
        self.config_file.write_text(json.dumps(self.config), encoding='utf-8')
        with mock.patch.object(self.window, '_confirm_unsaved_config_before_workflow', return_value=True), \
                mock.patch.object(self.window, '_start_cli_command', return_value=True) as start:
            self.assertTrue(self.window._start_bootstrap_task('rag'))
            self.assertEqual(start.call_args.args[2], ['bootstrap-rag', '--skip-prepare'])
            self.assertTrue(self.window._start_bootstrap_task('source_index'))
            self.assertEqual(start.call_args.args[2], ['bootstrap-source-index', '--skip-prepare'])

    def test_non_renpy_engines_disable_repair_export_and_revision_corpus_actions(self):
        from types import SimpleNamespace

        summary = SimpleNamespace(
            manifest_path='C:/Game/manifest.json',
            can_apply=True,
            status='allow',
        )
        manifest = {'mode': 'translation', 'chunks': [{'id': 'chunk-1'}]}
        self.window._doctor_check_completed = True
        self.window._doctor_check_passed = True
        self.window._doctor_has_errors = False
        self.window._revision_corpus_doctor_report_stale = False
        self.window._last_doctor_report_game_root = str(self.root / 'target')
        self.window._last_doctor_report = {'translated_task_count': 5}
        self.window._work_mode = WorkMode.REVISION

        for engine in ('rpgmaker_mv', 'sugarcube'):
            with self.subTest(engine=engine):
                self.window._context_library_config_snapshot = {'engine': engine}
                with (
                    mock.patch.object(self.window, '_current_diagnostics_manifest', return_value=(summary.manifest_path, manifest)),
                    mock.patch('gui_qt.app.repair_action_ready', return_value=True),
                ):
                    self.window._update_writeback_action_buttons(summary, running=False)
                self.assertFalse(self.window.repair_btn.isVisible())
                self.assertFalse(self.window.repair_btn.isEnabled())
                self.assertFalse(self.window.export_writeback_btn.isVisible())
                self.assertFalse(self.window.export_writeback_btn.isEnabled())

                allowed, _reason = self.window._revision_corpus_export_preflight()
                self.assertFalse(allowed)
                self.window._sync_revision_page_controls(running=False)
                self.assertFalse(self.window.revision_page.export_corpus_btn.isEnabled())
                self.assertFalse(self.window.revision_page.open_review_btn.isEnabled())

    def test_mv_context_metadata_setting_round_trips_in_schema(self):
        from gui_qt.settings import settings_schema

        field = settings_schema.ADVANCED_SETTING_FIELD_BY_KEY['mv_context_metadata_file']
        self.assertEqual(field.path, ('rpgmaker_mv', 'context_metadata_file'))
        self.assertTrue(field.allow_empty)
        self.assertTrue(settings_schema._existing_raw_accepted_by_runtime(field, 'context_metadata.json', 'context_metadata.json'))
        self.assertFalse(settings_schema._existing_raw_accepted_by_runtime(field, 123, ''))

    def test_mv_diagnostics_and_gui_offline_review_match_cli_core(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        import gemini_translate_batch as batch
        from gui_qt.command_dispatch import CommandKind

        # Diagnostics advertise review-keywords and mv-compatibility generically.
        generic_cmds = diagnostics_context.mv_cli_commands('python', 'batch.py')
        generic_text = '\n'.join(cmd.command for cmd in generic_cmds)
        self.assertIn('mv-compatibility --output json', generic_text)
        self.assertIn('mv-compatibility --export-dir <OUTPUT_DIR> --output json', generic_text)
        self.assertIn('review-keywords <MANIFEST>', generic_text)
        self.assertIn('review-keywords <MANIFEST> --output-dir <OUTPUT_DIR>', generic_text)

        pkg = self.root / 'gui_mv_kw_pkg'
        pkg.mkdir()
        manifest_path = pkg / 'manifest.json'
        results_path = pkg / 'results.jsonl'
        locator = {
            'engine': 'rpgmaker_mv',
            'schema_version': 1,
            'locator': {'file_rel_path': 'data/Map001.json', 'json_path': ['events', 1, 'list', 0, 'parameters', 0]},
        }
        new_resp = json.dumps({
            'candidates': [
                {'source': 'Copper Compass', 'suggested_target': '铜罗盘', 'category': 'item',
                 'confidence': 0.9, 'evidence': 's1', 'source_item_ids': ['s1']},
                {'source': 'data/Map001.json', 'suggested_target': '地图', 'category': 'other',
                 'confidence': 0.8, 'evidence': 's1', 'source_item_ids': ['s1']},
            ],
            'chunk_summary': '摘要',
            'summary_evidence_item_ids': ['s1'],
        }, ensure_ascii=False)
        old_resp = json.dumps([
            {'source': 'Copper Compass', 'suggested_target': '铜罗盘', 'category': 'item',
             'confidence': 0.9, 'evidence': 's1'},
            {'source': 'data/Map001.json', 'suggested_target': '地图', 'category': 'other',
             'confidence': 0.8, 'evidence': 's1'},
        ], ensure_ascii=False)
        manifest_data = {
            'version': 2,
            'mode': 'keyword_extraction',
            'execution': 'sync',
            'result_jsonl_path': str(results_path),
            'mv_preprocessing_identity': {'fixture': 'gui'},
            'chunks': [{
                'key': 'kw-1',
                'file_rel_path': 'data/Map001.json',
                'chunk_index': 1,
                'items': [{'id': 's1', 'file_rel_path': 'data/Map001.json',
                           'text': 'Bring the Copper Compass.', 'source_locator': locator}],
            }],
        }
        bound_cmds = diagnostics_context.build_cli_commands(
            python_exe='python',
            batch_script_path='batch.py',
            manifest_path=str(manifest_path),
            manifest=manifest_data,
            engine='rpgmaker_mv',
        )
        bound_text = '\n'.join(cmd.command for cmd in bound_cmds)
        self.assertIn(f'review-keywords {manifest_path}', bound_text)
        self.assertIn(f'export-keywords {manifest_path}', bound_text)

        # SugarCube hides the review_saved_btn; MV shows and enables it.
        self.window._set_work_mode(WorkMode.SYNC_KEYWORD_EXTRACTION, refresh_manifest_writeback=False)
        self.window._context_library_config_snapshot = {'engine': 'sugarcube'}
        self.window._sync_keywords_page_controls(running=False)
        self.assertTrue(self.window.keywords_page.review_saved_btn.isHidden())

        self.window._context_library_config_snapshot = self.config
        self.window._sync_keywords_page_controls(running=False)
        self.assertFalse(self.window.keywords_page.review_saved_btn.isHidden())
        self.assertTrue(self.window.keywords_page.review_saved_btn.isEnabled())

        # Verify both new and old saved MV results through real CLI envelope -> GUI finish handler.
        glossary_path = self.root / 'target' / 'glossary.json'
        glossary_path.write_text('{"preserve_terms":[],"normalize_map":{}}', encoding='utf-8')
        for label, resp_text, expect_inferred in (
            ('new', new_resp, False),
            ('old', old_resp, True),
        ):
            with self.subTest(kind=label):
                results_path.write_text(json.dumps({
                    'key': 'kw-1',
                    'response': {'candidates': [{'content': {'parts': [{'text': resp_text}]}}]},
                }, ensure_ascii=False) + '\n', encoding='utf-8')
                manifest_path.write_text(json.dumps(manifest_data, ensure_ascii=False), encoding='utf-8')
                before_manifest = manifest_path.read_bytes()
                before_results = results_path.read_bytes()
                before_glossary = glossary_path.read_bytes()

                with mock.patch.object(self.window, '_start_cli_command', return_value=True) as start:
                    self.assertTrue(self.window._on_review_saved_keywords(str(manifest_path)))
                self.assertEqual(start.call_args.args[0], CommandKind.REVIEW_KEYWORDS)
                cli_args = start.call_args.args[2]
                self.assertEqual(cli_args[:4], ['review-keywords', str(manifest_path), '--output', 'json'])

                stdout_buf = io.StringIO()
                with (
                    mock.patch.object(batch.legacy, 'TRANSLATOR_CONFIG', str(self.config_file)),
                    mock.patch.object(batch.legacy, 'CONFIG_FILE', str(self.root / 'no-api-keys.json')),
                    mock.patch.object(batch, 'run_sync_request', side_effect=AssertionError('no model calls')),
                    redirect_stdout(stdout_buf),
                    redirect_stderr(io.StringIO()),
                ):
                    code = batch.main(cli_args)
                self.assertEqual(code, 0)
                buf = self.window._command_dispatcher().buffer_for(CommandKind.REVIEW_KEYWORDS)
                buf.clear()
                buf.stdout_lines.extend(stdout_buf.getvalue().splitlines())
                self.window._finish_review_keywords_command(code, buf)

                facts = self.window.keywords_page.status_section.facts_label.text()
                self.assertIn('已处理请求块：1/1', facts)
                self.assertIn('合格候选：1 个去重 / 1 个原始', facts)
                self.assertIn('待复核隔离候选：1 个去重 / 1 个原始', facts)
                if expect_inferred:
                    self.assertIn('文本推断 1', facts)
                self.assertEqual(manifest_path.read_bytes(), before_manifest)
                self.assertEqual(results_path.read_bytes(), before_results)
                self.assertEqual(glossary_path.read_bytes(), before_glossary)

    def test_review_saved_keywords_start_failure_keeps_page_status_and_clears_identity(self):
        from gui_qt.command_dispatch import CommandKind
        from gui_qt.user_copy import KEYWORD_CANDIDATE_COPY

        pkg = self.root / 'gui_mv_kw_fail'
        pkg.mkdir()
        manifest_path = pkg / 'manifest.json'
        manifest_path.write_text('{}', encoding='utf-8')
        self.window._set_work_mode(WorkMode.SYNC_KEYWORD_EXTRACTION, refresh_manifest_writeback=False)
        self.window._context_library_config_snapshot = self.config
        self.window.keywords_page.set_workflow_status(
            'done',
            '保留状态',
            '启动失败不应覆盖',
            ['保留事实'],
        )
        status_section = self.window.keywords_page.status_section

        with mock.patch.object(self.window, '_start_cli_command', return_value=False) as start:
            started = self.window._on_review_saved_keywords(str(manifest_path))

        self.assertFalse(started)
        self.assertEqual(start.call_args.args[0], CommandKind.REVIEW_KEYWORDS)
        self.assertIsNone(getattr(self.window, '_pending_keyword_review_identity', None))
        self.assertNotEqual(
            status_section.status_badge.text(),
            KEYWORD_CANDIDATE_COPY['review_running_heading'],
        )
        self.assertEqual(status_section.status_badge.text(), '保留状态')
        self.assertEqual(status_section.facts_label.text(), '保留事实')

    def test_review_saved_keywords_stale_finish_resets_running_without_overwriting_page(self):
        from gui_qt.command_dispatch import CommandKind

        pkg = self.root / 'gui_mv_kw_stale'
        pkg.mkdir()
        manifest_path = pkg / 'manifest.json'
        manifest_path.write_text('{}', encoding='utf-8')
        self.window._set_work_mode(WorkMode.SYNC_KEYWORD_EXTRACTION, refresh_manifest_writeback=False)
        self.window._context_library_config_snapshot = self.config

        identity_a = ('proj-a', WorkMode.SYNC_KEYWORD_EXTRACTION, '', '', 1)
        identity_b = ('proj-b', WorkMode.SYNC_KEYWORD_EXTRACTION, '', '', 2)
        with (
            mock.patch.object(self.window, '_readiness_task_identity', return_value=identity_a),
            mock.patch.object(self.window, '_start_cli_command', return_value=True),
        ):
            self.assertTrue(self.window._on_review_saved_keywords(str(manifest_path)))

        self.assertEqual(self.window._pending_keyword_review_identity, identity_a)
        self.window._active_command = CommandKind.REVIEW_KEYWORDS.value
        self.window._set_task_running(True)
        self.window.keywords_page.set_workflow_status(
            'done',
            '新项目状态',
            '新项目说明',
            ['新项目事实'],
        )
        buf = self.window._command_dispatcher().buffer_for(CommandKind.REVIEW_KEYWORDS)
        buf.clear()
        buf.stdout_lines.append(json.dumps({
            'ok': True,
            'command': 'review-keywords',
            'result': {'summary': '旧项目结果'},
        }, ensure_ascii=False))

        with mock.patch.object(self.window, '_readiness_task_identity', return_value=identity_b):
            self.window._finish_review_keywords_command(0, buf)

        self.assertIsNone(self.window._pending_keyword_review_identity)
        self.assertEqual(self.window._active_command, '')
        self.assertFalse(bool(self.window._task_running))
        status_section = self.window.keywords_page.status_section
        self.assertEqual(status_section.status_badge.text(), '新项目状态')
        self.assertEqual(status_section.message_label.text(), '新项目说明')
        self.assertEqual(status_section.facts_label.text(), '新项目事实')


if __name__ == '__main__':
    unittest.main()
