import unittest

from gui_qt.reports.keyword_report import (
    summarize_keyword_export_output,
    summarize_keyword_result_from_manifest,
    summarize_keyword_review_envelope,
    summarize_sync_keyword_manifest,
    summarize_sync_keyword_output,
)


EXPORT_OUTPUT = """
Keyword candidates: 3 deduped from 5 raw
Chunk summaries: 2
JSONL: C:\\package\\keyword_candidates.jsonl
Markdown: C:\\package\\keyword_candidates.md
Summary JSONL: C:\\package\\keyword_chunk_summaries.jsonl
Summary Markdown: C:\\package\\keyword_chunk_summaries.md
"""


SYNC_OUTPUT = """
Sync keyword run: C:\\package\\sync_keywords
Keyword candidates: 2 deduped from 4 raw
Chunk summaries: 1
JSONL: C:\\package\\keyword_candidates.jsonl
Markdown: C:\\package\\keyword_candidates.md
Summary JSONL: C:\\package\\keyword_chunk_summaries.jsonl
Summary Markdown: C:\\package\\keyword_chunk_summaries.md
"""


class GuiKeywordReportTests(unittest.TestCase):
    def test_summarize_export_success_marks_done(self):
        update = summarize_keyword_export_output(EXPORT_OUTPUT, 0)

        self.assertEqual(update.status, "done")
        self.assertIn("关键词提取完成", update.heading)
        self.assertTrue(any("候选 JSONL" in fact for fact in update.facts))
        self.assertTrue(any("概要 Markdown" in fact for fact in update.facts))

    def test_summarize_export_nonzero_exit_fails(self):
        update = summarize_keyword_export_output("boom", 1)

        self.assertEqual(update.status, "failed")
        self.assertIn("导出中断", update.heading)

    def test_summarize_export_missing_candidate_stats_fails(self):
        update = summarize_keyword_export_output("JSONL: C:\\package\\out.jsonl\n", 0)

        self.assertEqual(update.status, "failed")
        self.assertIn("结果异常", update.heading)

    def test_summarize_sync_success_marks_done(self):
        update = summarize_sync_keyword_output(SYNC_OUTPUT, 0)

        self.assertEqual(update.status, "done")
        self.assertIn("同步关键词提取完成", update.heading)
        self.assertTrue(any("同步输出目录" in fact for fact in update.facts))

    def test_summarize_sync_no_work_marks_done(self):
        update = summarize_sync_keyword_output("No keyword source lines found.\n", 0)

        self.assertEqual(update.status, "done")
        self.assertIn("没有可提取的关键词源行", update.heading)

    def test_summarize_sync_nonzero_exit_fails(self):
        update = summarize_sync_keyword_output("boom", 1)

        self.assertEqual(update.status, "failed")
        self.assertIn("中断", update.heading)

    def test_summarize_sync_partial_contract_warns_and_keeps_report(self):
        update = summarize_sync_keyword_output(
            SYNC_OUTPUT
            + "Model contract chunk completeness: 1/2\n"
            + "Targeted retries: 1 requests / 1 items\n"
            + "Contract partial requests: 1\n",
            0,
        )

        self.assertEqual(update.status, "warning")
        self.assertIn("部分完成", update.heading)
        self.assertIn("请求块完整率：1/2", update.facts)
        self.assertIn("不完整请求：1 个", update.facts)

    def test_summarize_sync_contract_issue_without_missing_items_still_warns(self):
        update = summarize_sync_keyword_output(
            SYNC_OUTPUT
            + "Model contract chunk completeness: 2/2\n"
            + "Unresolved contract items: 0\n"
            + "Contract partial requests: 1\n",
            0,
        )

        self.assertEqual(update.status, "warning")
        self.assertIn("不完整请求：1 个", update.facts)

    def test_summarize_keyword_result_from_manifest_shows_completed_report_paths(self):
        summary = summarize_keyword_result_from_manifest({
            "_manifest_path": "C:\\package\\manifest.json",
            "keyword_export": {
                "markdown_path": "C:\\package\\keyword_candidates.md",
                "jsonl_path": "C:\\package\\keyword_candidates.jsonl",
                "summary_markdown_path": "C:\\package\\keyword_chunk_summaries.md",
                "summary_jsonl_path": "C:\\package\\keyword_chunk_summaries.jsonl",
                "summary": {
                    "candidate_count_deduped": 3,
                    "candidate_count_raw": 5,
                    "chunk_summary_count": 2,
                },
            },
        })

        self.assertIsNotNone(summary)
        self.assertEqual(summary.status, "safe")
        self.assertFalse(summary.can_apply)
        self.assertIn("关键词报告已生成", summary.heading)
        self.assertTrue(any("关键词候选：3 个去重 / 5 个原始" in fact for fact in summary.facts))
        self.assertTrue(any("候选 Markdown" in fact for fact in summary.facts))
        self.assertTrue(any("候选 Markdown：\n  C:\\package" in fact for fact in summary.facts))
        self.assertTrue(any("概要 JSONL" in fact for fact in summary.facts))

    def test_reports_show_processed_quarantined_and_retry_stats(self):
        output = (
            "Sync keyword run: C:\\package\\sync_keywords\n"
            "Processed chunks: 2/2\n"
            "Keyword candidates: 3 deduped from 4 raw\n"
            "Quarantined candidates: 2 pending review from 2 raw\n"
            "Chunk summaries: 2\n"
            "JSONL: C:\\package\\keyword_candidates.jsonl\n"
            "Markdown: C:\\package\\keyword_candidates.md\n"
            "Review JSONL: C:\\package\\keyword_candidates_review.jsonl\n"
            "Review Markdown: C:\\package\\keyword_candidates_review.md\n"
            "Summary JSONL: C:\\package\\keyword_chunk_summaries.jsonl\n"
            "Summary Markdown: C:\\package\\keyword_chunk_summaries.md\n"
            "Whole-chunk retries: 1 requests\n"
        )
        sync_update = summarize_sync_keyword_output(output, 0)
        self.assertIn("已处理请求块：2/2", sync_update.facts)
        self.assertIn("待复核隔离候选：2 个去重 / 2 个原始", sync_update.facts)
        self.assertIn("整块重试：1 次", sync_update.facts)
        self.assertTrue(any("待复核 JSONL" in fact for fact in sync_update.facts))

        export_update = summarize_keyword_export_output(output, 0)
        self.assertIn("已处理请求块：2/2", export_update.facts)
        self.assertIn("待复核隔离候选：2 个去重 / 2 个原始", export_update.facts)
        self.assertTrue(any("待复核 Markdown" in fact for fact in export_update.facts))

        manifest = {
            "_manifest_path": "C:\\package\\manifest.json",
            "job_state": "SYNC_COMPLETED",
            "sync_summary": {
                "request_count": 2,
                "successful_request_count": 2,
                "failed_request_count": 0,
                "contract_final_complete_chunks": 2,
                "whole_chunk_retry_requests": 1,
            },
            "keyword_export": {
                "markdown_path": "C:\\package\\keyword_candidates.md",
                "jsonl_path": "C:\\package\\keyword_candidates.jsonl",
                "review_markdown_path": "C:\\package\\keyword_candidates_review.md",
                "review_jsonl_path": "C:\\package\\keyword_candidates_review.jsonl",
                "summary": {
                    "parsed_chunks": 2,
                    "expected_chunks": 2,
                    "candidate_count_deduped": 3,
                    "candidate_count_raw": 4,
                    "quarantined_candidate_count": 2,
                    "quarantined_candidate_count_raw": 2,
                    "whole_chunk_retry_requests": 1,
                    "chunk_summary_count": 2,
                },
            },
        }
        manifest_update = summarize_sync_keyword_manifest(manifest)
        self.assertIn("已处理请求块：2/2", manifest_update.facts)
        self.assertIn("待复核隔离候选：2 个", manifest_update.facts)
        self.assertIn("整块重试：1 次", manifest_update.facts)

        result_summary = summarize_keyword_result_from_manifest(manifest)
        self.assertIsNotNone(result_summary)
        self.assertIn("已处理请求块：2/2", result_summary.facts)
        self.assertIn("待复核隔离候选：2 个去重 / 2 个原始", result_summary.facts)
        self.assertIn("整块重试：1 次", result_summary.facts)
        self.assertTrue(any("待复核 Markdown" in fact for fact in result_summary.facts))

    def test_summarize_keyword_review_envelope_covers_done_warning_and_error(self):
        done = summarize_keyword_review_envelope({
            "ok": True,
            "result": {
                "manifest_path": "C:\\mv\\manifest.json",
                "source_kind": "results_jsonl",
                "source_path": "C:\\mv\\results.jsonl",
                "summary": {
                    "parsed_chunks": 2,
                    "expected_chunks": 2,
                    "candidate_count_raw": 4,
                    "candidate_count_deduped": 2,
                    "quarantined_candidate_count_raw": 0,
                    "quarantined_candidate_count": 0,
                    "chunk_summary_count": 2,
                    "retry_needed_chunks": 0,
                    "whole_chunk_retry_requests": 0,
                },
                "valid_candidates_raw": 4,
                "valid_candidates_deduped": 2,
                "quarantined_candidates_raw": 0,
                "quarantined_candidates_deduped": 0,
                "chunk_summaries": 2,
                "retry_needed_chunks": 0,
                "whole_chunk_retry_requests": 0,
                "location_evidence": {
                    "valid_with_locations": 2,
                    "valid_with_cited_locations": 2,
                    "valid_with_inferred_locations": 0,
                    "quarantined_with_locations": 0,
                    "chunk_summaries_with_locations": 2,
                },
            },
        })
        self.assertEqual(done.status, "done")
        self.assertIn("已处理请求块：2/2", done.facts)
        self.assertIn("合格候选：2 个去重 / 4 个原始", done.facts)
        self.assertIn("待复核隔离候选：0 个去重 / 0 个原始", done.facts)
        self.assertIn("剧情概要：2 条", done.facts)
        self.assertIn("需重试请求块：0 个", done.facts)
        self.assertTrue(any("定位证据：合格 2 条，隔离 0 条，概要 2 条" in fact for fact in done.facts))

        warning = summarize_keyword_review_envelope({
            "ok": True,
            "result": {
                "manifest_path": "C:\\mv\\manifest.json",
                "source_kind": "checkpoint_completed",
                "source_path": "C:\\mv\\keyword_checkpoint\\completed",
                "summary": {
                    "parsed_chunks": 1,
                    "expected_chunks": 2,
                    "quarantined_reason_counts": {"source_is_file_path": 2},
                },
                "valid_candidates_raw": 3,
                "valid_candidates_deduped": 2,
                "quarantined_candidates_raw": 2,
                "quarantined_candidates_deduped": 1,
                "chunk_summaries": 1,
                "retry_needed_chunks": 1,
                "retry_needed_reason_counts": {"missing_chunk_rows": 1},
                "whole_chunk_retry_requests": 1,
                "location_evidence": {
                    "valid_with_locations": 2,
                    "valid_with_cited_locations": 0,
                    "valid_with_inferred_locations": 2,
                    "quarantined_with_locations": 1,
                    "chunk_summaries_with_locations": 1,
                },
                "review_jsonl_path": "C:\\out\\keyword_candidates_review.jsonl",
            },
        })
        self.assertEqual(warning.status, "warning")
        self.assertIn("合格候选：2 个去重 / 3 个原始", warning.facts)
        self.assertIn("待复核隔离候选：1 个去重 / 2 个原始", warning.facts)
        self.assertIn("需重试请求块：1 个（{'missing_chunk_rows': 1}）", warning.facts)
        self.assertIn("历史整块重试：1 次", warning.facts)
        self.assertTrue(any("文本推断 2" in fact for fact in warning.facts))
        self.assertIn("待复核 JSONL：C:\\out\\keyword_candidates_review.jsonl", warning.facts)

        failed = summarize_keyword_review_envelope(
            {
                "ok": False,
                "error": {
                    "code": "ENGINE_MANIFEST_MISMATCH",
                    "message": "Engine mismatch.",
                    "details": {"manifest_path": "C:\\mv\\manifest.json"},
                },
            },
            exit_code=4,
        )
        self.assertEqual(failed.status, "failed")
        self.assertIn("错误代码：ENGINE_MANIFEST_MISMATCH", failed.facts)
        self.assertEqual(failed.message, "Engine mismatch.")

if __name__ == "__main__":
    unittest.main()
