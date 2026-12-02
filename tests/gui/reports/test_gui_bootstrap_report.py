import unittest
from unittest import mock

from gui_qt.reports.bootstrap_report import (
    BootstrapProgressState,
    coerce_bool,
    create_bootstrap_progress_state,
    create_bootstrap_progress_tracker,
    format_bootstrap_progress_bar_label,
    format_bootstrap_progress_facts,
    format_remaining_duration_zh,
    idle_bootstrap_summary,
    read_batch_context_flags,
    summarize_rag_bootstrap_output,
    summarize_source_index_bootstrap_output,
    update_bootstrap_progress_from_line,
)


class GuiBootstrapReportTests(unittest.TestCase):
    def test_connection_failure_after_bounded_retries_keeps_resume_progress_visible(self):
        output = ('Source Index bootstrap final summary:\n- status: failed\n- prepared: False'
                  '\n- error_category: unavailable\n- retryable: True\n- exception_type: ConnectError'
                  '\n- failure_stage: embedding_request\n- attempt_count: 3'
                  '\n- checkpointed_embeddings: 16\n- upserted: 0')
        summary = summarize_source_index_bootstrap_output(output, 0)
        self.assertEqual(summary.status, 'failed')
        self.assertIn('向量服务或连接暂时不可用', summary.message)
        self.assertIn('再次预建', summary.message)
        facts = '\n'.join(summary.facts)
        self.assertIn('已尝试请求次数：3', facts)
        self.assertIn('自动重试策略：适用（有次数上限）', facts)
        self.assertIn('已保存向量进度：16', facts)
        self.assertIn('写入记录数：0', facts)

    def test_mv_failure_diagnostics_show_type_stage_status_and_request_attempts(self):
        for parser, header in ((summarize_rag_bootstrap_output, 'RAG bootstrap summary:'),
                               (summarize_source_index_bootstrap_output, 'Source Index bootstrap final summary:')):
            with self.subTest(parser=parser.__name__):
                summary = parser(header + '\n- status: failed\n- prepared: False'
                    '\n- error_category: rate_limit\n- retryable: True\n- http_status: 429'
                    '\n- exception_type: ClientError\n- provider_status: RESOURCE_EXHAUSTED'
                    '\n- failure_stage: embedding_request\n- attempt_count: 3'
                    '\n- batch_start: 1505\n- batch_end: 1520\n- batch_total: 16444'
                    '\n- phase_elapsed_seconds: 30.1\n- checkpointed_embeddings: 12272', 0)
                self.assertEqual(summary.status, 'failed')
                self.assertIn('限流或配额', summary.message)
                for fact in ('HTTP 状态：429', '失败阶段：请求向量', '异常类型：ClientError',
                             '已尝试请求次数：3', '1505-1520/16444'):
                    self.assertIn(fact, '\n'.join(summary.facts))
                self.assertIn('再次预建', summary.message)
                self.assertTrue(summary.findings)

    def test_mv_unknown_failure_and_missing_http_status_are_explicit(self):
        summary = summarize_source_index_bootstrap_output('Source Index bootstrap final summary:'
            '\n- status: failed\n- prepared: False\n- error_category: provider_error'
            '\n- failure_stage: embedding_request\n- exception_type: RemoteProtocolError'
            '\n- retryable: False', 0)
        self.assertIn('原因未知', summary.message)
        self.assertIn('HTTP 状态：未提供', summary.findings)
        self.assertIn('不代表再次预建必然失败', '\n'.join(summary.findings))

    def test_mv_local_failure_and_diagnostic_write_failure_remain_visible(self):
        summary = summarize_source_index_bootstrap_output('Source Index bootstrap final summary:'
            '\n- status: failed\n- prepared: False\n- error_category: local_error'
            '\n- failure_stage: checkpoint_save\n- exception_type: PermissionError'
            '\n- os_errno: 13\n- diagnostic_persistence_failed: True', 0)
        self.assertIn('本地文件', summary.message)
        self.assertIn('保存向量进度', '\n'.join(summary.facts))
        self.assertIn('未能写入索引目录', '\n'.join(summary.findings))

    def test_mv_progress_separates_embeddings_from_persisted_records(self):
        state = create_bootstrap_progress_state("source_index")
        state = update_bootstrap_progress_from_line(
            "MV context preparation: 20 segments, 4 reused, 16 pending.", state,
        )
        self.assertEqual(state.total_segments, 20)
        self.assertEqual(state.reused_embeddings, 4)
        state = update_bootstrap_progress_from_line("MV context embedding batch: 1-16/16.", state)
        self.assertIn("0/16", format_bootstrap_progress_bar_label(state))
        self.assertIn("正在处理向量", format_bootstrap_progress_bar_label(state))
        state = update_bootstrap_progress_from_line("MV context embedding progress: 16/16", state)
        self.assertEqual(state.embedding_done, 16)
        self.assertEqual(state.stored_segments, 0)
        self.assertIn("本轮向量处理：16/16", format_bootstrap_progress_facts(state))
        state = update_bootstrap_progress_from_line("MV context checkpoint progress: 20/20 saved, 4 resumed.", state)
        self.assertEqual((state.checkpointed_embeddings, state.resumed_embeddings), (20, 4))
        self.assertEqual(state.stored_segments, 0)
        self.assertIn("已保存向量进度：20 片段（可续建）", format_bootstrap_progress_facts(state))
        self.assertIn("本次恢复向量：4 片段", format_bootstrap_progress_facts(state))
        state = update_bootstrap_progress_from_line("MV context validation started.", state)
        self.assertIn("正在校验", format_bootstrap_progress_bar_label(state))
        state = update_bootstrap_progress_from_line("MV context persistence started.", state)
        self.assertIn("正在保存", format_bootstrap_progress_bar_label(state))
        self.assertEqual(state.stored_segments, 0)
        state = update_bootstrap_progress_from_line("MV context preparation complete: 20 segments.", state)
        self.assertEqual(state.stored_segments, 20)
        self.assertEqual(state.phase, "done")
        self.assertEqual(format_bootstrap_progress_bar_label(state), "100%（20/20）")

    def test_mv_empty_or_fully_reused_index_does_not_stay_in_scanning(self):
        for total in (0, 20):
            with self.subTest(total=total):
                state = create_bootstrap_progress_state("source_index")
                state = update_bootstrap_progress_from_line(
                    f"MV context preparation: {total} segments, {total} reused, 0 pending.", state,
                )
                self.assertIn("正在校验", format_bootstrap_progress_bar_label(state))
                state = update_bootstrap_progress_from_line(
                    f"MV context preparation complete: {total} segments.", state,
                )
                self.assertNotIn("扫描", format_bootstrap_progress_bar_label(state))
                self.assertEqual(state.stored_segments, total)

    def test_renpy_source_checkpoint_progress_reaches_done_after_publication(self):
        state = create_bootstrap_progress_state("source_index")
        for line in (
            "Source index preparation: 20 segments, 4 reused, 16 pending.",
            "Source index embedding progress: 16/16",
            "Source index checkpoint progress: 16/20 saved, 4 resumed.",
            "Source index persistence started.",
            "Source index validation started.",
        ):
            state = update_bootstrap_progress_from_line(line, state)
            self.assertEqual(state.stored_segments, 0)
        self.assertEqual((state.checkpointed_embeddings, state.resumed_embeddings), (16, 4))
        state = update_bootstrap_progress_from_line("Source index preparation complete: 20 segments.", state)
        self.assertEqual((state.phase, state.stored_segments), ("done", 20))

    def test_mv_preparation_result_preserves_empty_missing_and_failed(self):
        for parser, header in ((summarize_rag_bootstrap_output, 'RAG bootstrap summary:'),
                               (summarize_source_index_bootstrap_output, 'Source Index bootstrap final summary:')):
            with self.subTest(parser=parser.__name__):
                ready = parser(header + '\n- status: ready\n- prepared: True\n- scanned: 0', 0)
                self.assertEqual(ready.status, 'ready')
                self.assertIn('0 条', ready.message)
                self.assertNotIn('模板', ready.message)
                missing = parser(header + '\n- status: missing\n- prepared: False\n- reason: no_reviewed_history', 0)
                self.assertEqual(missing.status, 'warning')
                self.assertIn('独立审阅', missing.message)
                failed = parser(header + '\n- status: failed\n- prepared: False', 0)
                self.assertEqual(failed.status, 'failed')

    def test_failed_mv_bootstrap_shows_durable_progress_and_resume_without_claiming_readiness(self):
        for parser, header in ((summarize_rag_bootstrap_output, 'RAG bootstrap summary:'),
                               (summarize_source_index_bootstrap_output, 'Source Index bootstrap final summary:')):
            with self.subTest(parser=parser.__name__):
                summary = parser(header + '\n- status: failed\n- prepared: False\n- embedded: 32'
                    '\n- checkpointed_embeddings: 48\n- resumed_embeddings: 16\n- upserted: 0', 0)
                self.assertEqual(summary.status, 'failed')
                self.assertIn('再次预建', summary.message)
                self.assertIn('不会用于翻译', summary.message)
                self.assertIn('已保存向量进度：48', summary.facts)
                self.assertIn('恢复向量数：16', summary.facts)
                self.assertIn('写入记录数：0', summary.facts)

    def test_coerce_bool_accepts_common_literals(self):
        self.assertTrue(coerce_bool("true", False))
        self.assertTrue(coerce_bool("ON", False))
        self.assertFalse(coerce_bool("off", True))
        self.assertTrue(coerce_bool(True, False))
        self.assertTrue(coerce_bool(1, False))
        self.assertFalse(coerce_bool(0, True))

    def test_read_batch_context_flags_defaults(self):
        flags = read_batch_context_flags({})
        self.assertFalse(flags["rag_enabled"])
        self.assertFalse(flags["source_index_enabled"])
        self.assertTrue(flags["bootstrap_on_build"])

    def test_read_batch_context_flags_reads_nested_config(self):
        flags = read_batch_context_flags(
            {
                "batch": {
                    "rag": {"enabled": True, "bootstrap_on_build": False},
                    "source_index": {"enabled": True},
                }
            }
        )
        self.assertTrue(flags["rag_enabled"])
        self.assertTrue(flags["source_index_enabled"])
        self.assertFalse(flags["bootstrap_on_build"])

    def test_read_batch_context_flags_propagates_resolver_failures(self):
        with mock.patch(
            "foundation.project_context_settings.resolve_batch_context_flags",
            side_effect=PermissionError("denied"),
        ):
            with self.assertRaises(PermissionError):
                read_batch_context_flags({})

    def test_summarize_rag_bootstrap_output_marks_disabled(self):
        summary = summarize_rag_bootstrap_output(
            "RAG is disabled. Enable batch.rag.enabled=true before bootstrapping.\n",
            0,
        )
        self.assertEqual(summary.status, "warning")
        self.assertEqual(summary.kind, "rag")

    def test_summarize_rag_bootstrap_output_marks_success(self):
        output = """
RAG bootstrap summary:
- store_dir: logs/rag_store/demo
- files_scanned: 2
- scanned: 5
- embedded: 3
- resumed_embeddings: 2
- checkpointed_embeddings: 5
- upserted: 3
- history_records_before: 0
- history_records_after: 3
"""
        summary = summarize_rag_bootstrap_output(output, 0)
        self.assertEqual(summary.status, "ready")
        self.assertIn("存储目录：logs/rag_store/demo", summary.facts)
        self.assertIn("恢复向量数：2", summary.facts)
        self.assertIn("已保存向量进度：5", summary.facts)

    def test_partial_renpy_history_checkpoint_is_reported_as_a_failure(self):
        summary = summarize_rag_bootstrap_output(
            "RAG bootstrap summary:\n- checkpointed_embeddings: 16\n- error: interrupted\n", 0,
        )
        self.assertEqual(summary.status, "failed")
        self.assertIn("已保存向量进度：16", summary.facts)
        self.assertIn("再次预建", summary.message)

    def test_summarize_rag_bootstrap_output_marks_empty_scan_as_warning(self):
        output = """
RAG bootstrap summary:
- files_scanned: 0
- scanned: 0
- upserted: 0
"""
        summary = summarize_rag_bootstrap_output(output, 0)
        self.assertEqual(summary.status, "warning")

    def test_summarize_source_index_bootstrap_output_marks_failure(self):
        summary = summarize_source_index_bootstrap_output("TL dir does not exist", 1)
        self.assertEqual(summary.status, "failed")

    def test_summarize_source_index_bootstrap_output_marks_success(self):
        output = """
Source Index bootstrap final summary:
- store_dir: logs/source_index_store/demo
- files_scanned: 1
- scanned: 4
- embedded: 2
- upserted: 2
- history_records_after: 4
"""
        summary = summarize_source_index_bootstrap_output(output, 0)
        self.assertEqual(summary.status, "ready")
        self.assertEqual(summary.kind, "source_index")

    def test_idle_bootstrap_summary_is_idle(self):
        summary = idle_bootstrap_summary()
        self.assertEqual(summary.status, "idle")

    def test_update_bootstrap_progress_from_pre_run_and_embedding_lines(self):
        state = create_bootstrap_progress_state("source_index")
        state = update_bootstrap_progress_from_line(
            "- Total segments scanned from files: 28886",
            state,
        )
        state = update_bootstrap_progress_from_line(
            "- Unchanged segments (reusing embeddings): 9409",
            state,
        )
        state = update_bootstrap_progress_from_line(
            "- New/updated segments (need embeddings): 19477",
            state,
        )
        state = update_bootstrap_progress_from_line(
            "Reused embeddings written: 9409.",
            state,
        )
        state = update_bootstrap_progress_from_line(
            "Source index embedding progress: 64/19477 scanned, 64 embedded, 9473 stored.",
            state,
        )

        self.assertEqual(state.total_segments, 28886)
        self.assertEqual(state.reused_embeddings, 9409)
        self.assertEqual(state.embedding_total, 19477)
        self.assertEqual(state.embedding_done, 64)
        self.assertEqual(state.stored_segments, 9473)

        facts = format_bootstrap_progress_facts(state)
        self.assertIn("入库进度：9473/28886 片段（32%）", facts)
        self.assertIn("本轮向量生成：64/19477", facts)

    def test_update_bootstrap_progress_uses_embedded_count_not_scanned(self):
        state = create_bootstrap_progress_state("source_index")
        state = update_bootstrap_progress_from_line(
            "- Total segments scanned from files: 100",
            state,
        )
        state = update_bootstrap_progress_from_line(
            "- New/updated segments (need embeddings): 100",
            state,
        )
        state = update_bootstrap_progress_from_line(
            "Source index embedding progress: 80/100 scanned, 64 embedded, 50 stored.",
            state,
        )

        self.assertEqual(state.embedding_done, 64)

    def test_format_remaining_duration_zh(self):
        self.assertEqual(format_remaining_duration_zh(0), "即将完成")
        self.assertEqual(format_remaining_duration_zh(45), "约剩 45 秒")
        self.assertEqual(format_remaining_duration_zh(125), "约剩 2 分 5 秒")
        self.assertEqual(format_remaining_duration_zh(3720), "约剩 1 小时 2 分")

    def test_bootstrap_progress_tracker_waits_for_second_sample_before_rate(self):
        tracker = create_bootstrap_progress_tracker()
        state = BootstrapProgressState(
            kind="source_index",
            total_segments=100,
            stored_segments=20,
        )
        tracker.observe(state, now=10.0)
        self.assertIsNone(tracker.seconds_per_segment)
        # Before a second sample, ETA may still use the elapsed/stored fallback rate.
        self.assertEqual(tracker.estimate_remaining_seconds(state, now=15.0), 20)

        state = BootstrapProgressState(
            kind="source_index",
            total_segments=100,
            stored_segments=36,
        )
        tracker.observe(state, now=20.0)
        self.assertIsNotNone(tracker.seconds_per_segment)

    def test_bootstrap_progress_tracker_estimates_remaining_seconds(self):
        tracker = create_bootstrap_progress_tracker()
        state = BootstrapProgressState(
            kind="source_index",
            total_segments=100,
            stored_segments=20,
        )
        tracker.observe(state, now=10.0)
        self.assertEqual(tracker.estimate_remaining_seconds(state, now=20.0), 40)

        state = BootstrapProgressState(
            kind="source_index",
            total_segments=100,
            stored_segments=36,
        )
        tracker.observe(state, now=20.0)
        self.assertEqual(tracker.estimate_remaining_seconds(state, now=20.0), 40)
        self.assertEqual(tracker.estimate_remaining_seconds(state, now=25.0), 35)

    def test_bootstrap_progress_tracker_accepts_zero_timestamp(self):
        tracker = create_bootstrap_progress_tracker()
        state = BootstrapProgressState(
            kind="source_index",
            total_segments=100,
            stored_segments=20,
        )
        tracker.observe(state, now=0.0)

        state = BootstrapProgressState(
            kind="source_index",
            total_segments=100,
            stored_segments=40,
        )
        tracker.observe(state, now=10.0)

        self.assertEqual(tracker.estimate_remaining_seconds(state, now=10.0), 30)

    def test_format_bootstrap_progress_bar_label_includes_eta(self):
        state = BootstrapProgressState(
            kind="source_index",
            total_segments=28886,
            stored_segments=9473,
        )
        label = format_bootstrap_progress_bar_label(state, 4525)
        self.assertIn("32%（9473/28886）", label)
        self.assertIn("约剩 1 小时 15 分", label)


if __name__ == "__main__":
    unittest.main()
