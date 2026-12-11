"""Context-library status collection must stay off the GUI thread."""

from __future__ import annotations

import unittest
import os
from queue import Empty
from unittest import mock

try:
    from gui_qt.workers.context_library_worker import (
        ContextLibraryStatusJob,
        ContextLibraryStatusResult,
        collect_context_library_status,
        run_context_library_status_in_subprocess,
    )
    from gui_qt.runtime.operation_identity import context_library_config_digest
except ImportError as exc:
    collect_context_library_status = None  # type: ignore[assignment]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


def _emit_large_context_result(base_dir, _config, _config_file, result_queue):
    result_queue.put(ContextLibraryStatusResult(
        base_dir, '', {'pid': os.getpid(), 'padding': 'x' * 500_000}, 'fixture',
    ))


@unittest.skipIf(
    collect_context_library_status is None,
    f"GUI dependencies are unavailable: {IMPORT_ERROR}",
)
class ContextLibraryStatusCollectionTests(unittest.TestCase):
    def test_collects_fingerprint_and_status_for_one_project(self) -> None:
        status = {"overall_status": "published", "injectable": True}
        with (
            mock.patch(
                "gemini_translate_batch.compute_current_project_analysis_fingerprint",
                return_value="fp-1",
            ) as fingerprint,
            mock.patch(
                "quality_review.project_analysis.collect_project_analysis_status",
                return_value=status,
            ) as collect_status,
            mock.patch(
                "quality_review.project_analysis.format_status_label",
                return_value="已启用",
            ),
            mock.patch(
                "gui_qt.reports.bootstrap_report.read_batch_context_flags",
                return_value={"rag_enabled": True},
            ) as read_flags,
        ):
            config = {"batch": {"rag": {"enabled": True}}}
            result = collect_context_library_status("C:/Games/Demo/work", config)

        self.assertEqual(result.base_dir, "C:/Games/Demo/work")
        self.assertEqual(result.live_fingerprint, "fp-1")
        self.assertEqual(result.status, status)
        self.assertEqual(result.label, "已启用")
        self.assertTrue(result.context_flags["rag_enabled"])
        self.assertEqual(
            result.config_digest,
            context_library_config_digest(config, context_flags=result.context_flags),
        )
        read_flags.assert_called_once_with(
            config,
            game_root="C:/Games/Demo/work",
        )
        fingerprint.assert_called_once_with("C:/Games/Demo/work")
        collect_status.assert_called_once_with(
            base_dir="C:/Games/Demo/work",
            expected_source_fingerprint="fp-1",
        )

    def test_collection_failure_returns_readable_result(self) -> None:
        with mock.patch(
            "gemini_translate_batch.compute_current_project_analysis_fingerprint",
            side_effect=OSError("broken store"),
        ):
            result = collect_context_library_status("C:/Games/Demo/work")

        self.assertIsNone(result.status)
        self.assertIn("读取失败", result.label)
        self.assertIn("broken store", result.error)
        self.assertEqual(
            result.config_digest,
            context_library_config_digest({}, context_flags=result.context_flags),
        )

    def test_cancelled_queued_job_completes_without_scanning(self) -> None:
        job = ContextLibraryStatusJob("C:/Games/Demo/work")
        completed = []
        job.signals.completed.connect(completed.append)
        job.request_cancel()

        with mock.patch(
            "gui_qt.workers.context_library_worker.collect_context_library_status"
        ) as collect:
            job.run()

        collect.assert_not_called()
        self.assertEqual(completed, [None])

    def test_job_uses_isolated_collector_with_frozen_config(self) -> None:
        config = {'batch': {'rag': {'enabled': True}}}
        job = ContextLibraryStatusJob('project', config, config_file='chosen.json')
        config['batch']['rag']['enabled'] = False
        result = ContextLibraryStatusResult('project', '', None, 'fixture')
        completed = []
        job.signals.completed.connect(completed.append)
        with mock.patch(
            'gui_qt.workers.context_library_worker.run_context_library_status_in_subprocess',
            return_value=result,
        ) as isolated, mock.patch(
            'gui_qt.workers.context_library_worker.collect_context_library_status',
        ) as in_process:
            job.run()
        in_process.assert_not_called()
        self.assertEqual(completed, [result])
        self.assertTrue(isolated.call_args.args[1]['batch']['rag']['enabled'])
        self.assertEqual(isolated.call_args.kwargs['config_file'], 'chosen.json')
        self.assertFalse(isolated.call_args.kwargs['should_cancel']())
        job.request_cancel()
        self.assertTrue(isolated.call_args.kwargs['should_cancel']())

    def test_large_result_is_drained_from_a_real_separate_process(self) -> None:
        with mock.patch(
            'gui_qt.workers.context_library_worker._context_status_process_entry',
            _emit_large_context_result,
        ):
            result = run_context_library_status_in_subprocess('', timeout_s=20)
        self.assertIsNotNone(result)
        self.assertNotEqual(result.status['pid'], os.getpid())
        self.assertEqual(len(result.status['padding']), 500_000)

    def _process_context(self):
        ctx, process, result_queue = mock.Mock(), mock.Mock(), mock.Mock()
        ctx.Process.return_value = process
        ctx.Queue.return_value = result_queue
        process.is_alive.return_value = False
        return ctx, process, result_queue

    def test_spawn_failure_closes_resources_without_inprocess_scan(self) -> None:
        ctx, process, result_queue = self._process_context()
        process.start.side_effect = OSError('spawn failed')
        with mock.patch(
            'gui_qt.workers.context_library_worker.mp.get_context', return_value=ctx,
        ), mock.patch(
            'gui_qt.workers.context_library_worker.collect_context_library_status',
        ) as in_process:
            result = run_context_library_status_in_subprocess('')
        self.assertIn('无法启动', result.error)
        in_process.assert_not_called()
        result_queue.close.assert_called_once()
        result_queue.join_thread.assert_called_once()
        process.close.assert_called_once()

    def test_running_cancellation_terminates_child_and_closes_queue(self) -> None:
        ctx, process, result_queue = self._process_context()
        process.is_alive.side_effect = (True, True, False)
        result_queue.get.side_effect = Empty
        cancelled = iter((False, False, True))
        with mock.patch(
            'gui_qt.workers.context_library_worker.mp.get_context', return_value=ctx,
        ):
            result = run_context_library_status_in_subprocess('', should_cancel=lambda: next(cancelled))
        self.assertIsNone(result)
        process.terminate.assert_called_once()
        result_queue.close.assert_called_once()
        result_queue.join_thread.assert_called_once()
        process.close.assert_called_once()

    def test_timeout_returns_error_and_reclaims_child(self) -> None:
        ctx, process, result_queue = self._process_context()
        process.is_alive.side_effect = (True, False)
        with mock.patch(
            'gui_qt.workers.context_library_worker.mp.get_context', return_value=ctx,
        ), mock.patch(
            'gui_qt.workers.context_library_worker.time.monotonic', side_effect=(0, 2),
        ):
            result = run_context_library_status_in_subprocess('', timeout_s=1)
        self.assertIn('超时', result.error)
        process.terminate.assert_called_once()
        result_queue.close.assert_called_once()
        process.close.assert_called_once()

    def test_child_exit_without_result_and_broken_pipe_complete_with_error(self) -> None:
        for queue_error in (Empty, EOFError):
            with self.subTest(error=queue_error):
                ctx, process, result_queue = self._process_context()
                process.exitcode = 7
                result_queue.get.side_effect = queue_error
                with mock.patch(
                    'gui_qt.workers.context_library_worker.mp.get_context', return_value=ctx,
                ):
                    result = run_context_library_status_in_subprocess('')
                self.assertIn('code=7', result.error)
                result_queue.close.assert_called_once()
                process.close.assert_called_once()

    def test_unexpected_process_failure_still_completes_job(self) -> None:
        job = ContextLibraryStatusJob('')
        completed = []
        job.signals.completed.connect(completed.append)
        with mock.patch(
            'gui_qt.workers.context_library_worker.run_context_library_status_in_subprocess',
            side_effect=OSError('IPC unavailable'),
        ):
            job.run()
        self.assertEqual(len(completed), 1)
        self.assertIn('无法启动', completed[0].error)

    def test_sugarcube_status_skips_renpy_analysis_and_disables_unsupported_flags(self) -> None:
        config = {
            "engine": "sugarcube",
            "batch": {
                "rag": {"enabled": True},
                "source_index": {"enabled": True},
                "project_analysis": {"enabled": True, "inject_published_brief": True},
            },
            "sync": {
                "source_index": {"enabled": True},
                "project_analysis": {"inject_published_brief": True},
            },
        }
        with mock.patch(
            "gemini_translate_batch.compute_current_project_analysis_fingerprint"
        ) as renpy_scan:
            result = collect_context_library_status("C:/Games/SugarDemo", config)

        renpy_scan.assert_not_called()
        self.assertEqual(result.status, {"overall_status": "unsupported"})
        self.assertEqual(result.label, "SugarCube 项目分析当前未支持")
        self.assertFalse(result.context_flags["rag_enabled"])
        self.assertFalse(result.context_flags["source_index_enabled"])
        self.assertFalse(result.context_flags["project_analysis_enabled"])
        self.assertFalse(result.context_flags["project_analysis_inject_enabled"])


if __name__ == "__main__":
    unittest.main()
