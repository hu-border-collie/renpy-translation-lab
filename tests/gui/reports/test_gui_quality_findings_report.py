import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gui_qt.project_state import ProjectState
from gui_qt.reports.quality_findings_report import (
    acknowledged_finding_ids_from_manifest,
    build_quality_findings_report,
    filter_quality_items,
    persist_quality_acknowledgement,
    normalize_quality_finding,
    parse_quality_findings_jsonl,
    quality_issues_report_ready,
    resolve_quality_findings_path,
)


FINDING_1 = {
    "finding_id": "f1",
    "reason_code": "quality.typography.cjk_latin_spacing",
    "disposition": "warning",
    "severity": "medium",
    "item_id": "item-1",
    "file": "script.rpy",
    "line": 10,
    "source": "Hello",
    "translation": "你好iPhone",
    "evidence": "{\"token\": \"iPhone\"}",
    "suggestion": "Insert spacing.",
}

FINDING_2 = {
    "finding_id": "f2",
    "reason_code": "quality.renpy.wait_tag_inside_cjk",
    "disposition": "blocker",
    "severity": "high",
    "item_id": "item-2",
    "file": "day1.rpy",
    "line": 20,
    "source": "Hi",
    "translation": "你{w=0.5}好",
    "evidence": "{\"match\": \"你{w=0.5}好\"}",
    "suggestion": "Move tag.",
}

REPORT_TEXT = "\n".join(json.dumps(item, ensure_ascii=False) for item in (FINDING_1, FINDING_2)) + "\n"


class QualityFindingsReportTests(unittest.TestCase):
    def test_durable_ack_refreshes_cached_full_and_lite_views_without_changing_gate(self):
        import gemini_translate_batch as batch
        from execution.sync_run_contracts import build_run_id
        from quality_review import translation_quality

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / build_run_id()
            root.mkdir()
            (root / "state.sqlite3").touch()
            path = root / "check_manifest.json"
            report = root / "quality_findings.jsonl"
            findings = [translation_quality.normalize_finding(f) for f in (FINDING_1, FINDING_2)]
            report.write_text("".join(json.dumps(f) + "\n" for f in findings), encoding="utf-8")
            gate = {"decision": "deny", "can_apply": False, "quality_blocker_count": 1}
            path.write_text(json.dumps({
                "durable_sync": True, "execution": "sync", "chunks": ["x" * 300000],
                "last_quality_findings_path": str(report),
                "last_check_summary": {
                    "quality_gate": translation_quality.summarize_quality_gate(findings),
                    "writeback_gate": gate,
                },
            }), encoding="utf-8")
            state = ProjectState()
            original = path.read_bytes()
            with mock.patch.object(batch, "require_manifest_project_match"):
                for lite in (True, False):
                    state.load_manifest_file(path, lite=lite)
                for unack, count in ((False, 1), (True, 0)):
                    updated = persist_quality_acknowledgement(
                        str(path), finding_ids=["f1", "f2"], unack=unack,
                    )
                    self.assertEqual(updated["quality_gate"]["acknowledged_count"], count)
                    for lite in (True, False):
                        loaded = state.load_manifest_file(path, lite=lite)
                        summary = loaded["last_check_summary"]
                        self.assertEqual(summary["quality_gate"], updated["quality_gate"])
                        self.assertEqual(summary["writeback_gate"], gate)
                        self.assertEqual(loaded["quality_acknowledged_finding_ids"], [] if unack else ["f1"])
            self.assertEqual(path.read_bytes(), original)

    def test_parse_and_normalize_report(self):
        entries = parse_quality_findings_jsonl(REPORT_TEXT)
        items = [normalize_quality_finding(entry) for entry in entries]

        self.assertEqual(len(items), 2)
        self.assertEqual(items[0].file_rel_path, "script.rpy")
        self.assertEqual(items[0].line, 10)
        self.assertEqual(items[1].disposition, "blocker")

    def test_build_report_from_text(self):
        manifest = {
            "_manifest_path": "C:\\pkg\\manifest.json",
            "last_check_summary": {
                "quality_gate": {
                    "decision": "needs_review",
                    "warning_count": 1,
                    "blocker_count": 1,
                }
            },
        }
        report = build_quality_findings_report(
            manifest,
            manifest_path="C:\\pkg\\manifest.json",
            report_text=REPORT_TEXT,
        )

        self.assertEqual(report.status, "ok")
        self.assertEqual(len(report.items), 2)
        self.assertEqual(report.reason_counts["quality.renpy.wait_tag_inside_cjk"], 1)
        self.assertIn("其中 1 条已被项目配置提升为 blocker", report.message)

    def test_choice_label_paragraph_uses_localized_shared_reason(self):
        from quality_review import translation_quality

        reason = translation_quality.REASON_CHOICE_LABEL_PARAGRAPH
        items = translation_quality.check_quality([{
            "unit_role": "choice_label", "source": "Inspect the log", "file": "story.html",
            "translation": "工作台旁的提灯照亮了装满零件的木箱，两名工匠放下手里的工具，把桌面上刚绘好的图纸推到门口以便大家一起核对。",
        }])
        report = build_quality_findings_report(
            {}, report_text="\n".join(json.dumps(item) for item in items),
        )
        self.assertEqual(report.reason_counts[reason], 1)
        self.assertIn("短选项疑似填入段落正文", "\n".join(report.detail_lines))

    def test_sugarcube_body_mismatch_displays_both_passages_and_branches(self):
        from quality_review import translation_quality

        item = translation_quality.make_sugarcube_body_mismatch_finding(
            {'item_id': 'target-id', 'file': 'story.html', 'line': 13, 'source': 'The captain checks the map.'},
            {'signal': 'exclusive_branch',
             'target': {'passage': 'Signal Tower', 'line': 14, 'item_id': 'target-id',
                        'branch': [{'kind': 'else', 'condition': ''}]},
             'matched': {'passage': 'Signal Tower', 'line': 11, 'item_id': 'matched-id',
                         'branch': [{'kind': 'if', 'condition': '$storm'}],
                         'source': 'The navigator boards the ferry.'}},
        )
        self.assertEqual(translation_quality.validate_finding(item, require_known_reason_code=True), [])
        report = build_quality_findings_report({}, report_text=json.dumps(item))
        self.assertEqual(report.items[0].disposition, 'warning')
        details = '\n'.join(report.detail_lines)
        self.assertIn('SugarCube 正文疑似跨页或跨分支错配', details)
        self.assertIn('定位 Signal Tower · 第 14 行 · else', details)
        self.assertIn('对照 Signal Tower · 第 11 行 · if $storm', details)
        self.assertIn('对照 ID matched-id', details)

    def test_sugarcube_similar_passages_show_comparison_and_witness(self):
        from quality_review import translation_quality

        item = translation_quality.make_sugarcube_body_mismatch_finding(
            {'item_id': 'second', 'source': 'The ferry leaves.', 'translation': '塔楼上的钟响了。'},
            {'signal': 'similar_cross_passage', 'similarity': 0.875,
             'target': {'passage': 'Pier', 'line': 8, 'item_id': 'second'},
             'matched': {'passage': 'Tower', 'line': 2, 'item_id': 'first',
                         'source': 'The bell rings.', 'translation': '塔楼上的钟声响了。'},
             'supporting_match': {'target_id': 'later', 'matched_id': 'earlier'}},
        )
        details = '\n'.join(build_quality_findings_report({}, report_text=json.dumps(item)).detail_lines)
        self.assertIn('译文可见文字相似度 87.5%', details)
        self.assertIn('对照译文 塔楼上的钟声响了。', details)
        self.assertIn('同序佐证 ID later ↔ earlier', details)
        self.assertNotIn('互斥分支', details)

    def test_mv_epistemic_leak_uses_localized_reason_and_details(self):
        from quality_review import translation_quality

        item = translation_quality.make_mv_epistemic_leak_finding(
            {'item_id': 'mv-1', 'file': 'data/Map001.json', 'line': 0,
             'source': 'Stranger?', 'translation': '赛德里克王子？'},
            details={
                'leak_kind': 'identity',
                'guard_id': 'stranger_identity',
                'matched_terms': ['赛德里克王子'],
                'target_act': 'act1',
                'target_route': 'main',
                'source_act': 'act3',
                'source_route': 'main',
            },
        )
        self.assertEqual(translation_quality.validate_finding(item, require_known_reason_code=True), [])
        details = '\n'.join(build_quality_findings_report({}, report_text=json.dumps(item)).detail_lines)
        self.assertIn('RPG Maker MV 疑似提前剧透或跨幕信息泄露', details)
        self.assertIn('身份提前泄露', details)
        self.assertIn('命中词：赛德里克王子', details)
        self.assertIn('守卫 ID stranger_identity', details)

    def test_quality_issues_report_ready_uses_manifest_gate(self):
        self.assertTrue(
            quality_issues_report_ready(
                {"last_check_summary": {"quality_gate": {"warning_count": 3}}}
            )
        )
        self.assertFalse(
            quality_issues_report_ready(
                {"last_check_summary": {"quality_gate": {"warning_count": 0}}}
            )
        )

    def test_resolve_quality_paths_prefers_revision_apply_summary(self):
        manifest = {
            "last_revision_preview": {
                "quality_findings_path": "preview/quality_findings.jsonl",
            },
            "revision_apply_summary": {
                "quality_findings_path": "apply/quality_findings.apply.jsonl",
            },
        }
        self.assertEqual(
            resolve_quality_findings_path(manifest),
            "apply/quality_findings.apply.jsonl",
        )

        blocked_manifest = {
            "last_revision_preview": {
                "quality_findings_path": "preview/quality_findings.jsonl",
            },
            "last_revision_apply_summary": {
                "quality_findings_path": "blocked/quality_findings.apply.jsonl",
            },
        }
        self.assertEqual(
            resolve_quality_findings_path(blocked_manifest),
            "blocked/quality_findings.apply.jsonl",
        )
        import gemini_translate_batch as batch

        self.assertEqual(
            batch.resolve_quality_findings_path(blocked_manifest),
            resolve_quality_findings_path(blocked_manifest),
        )

    def test_acknowledged_finding_ids_from_manifest(self):
        self.assertEqual(
            acknowledged_finding_ids_from_manifest(
                {"quality_acknowledged_finding_ids": ["f1", "f2", "", None]}
            ),
            {"f1", "f2"},
        )

    def test_persist_quality_acknowledgement_updates_manifest_only(self):
        base = Path(tempfile.mkdtemp())
        manifest_path = base / "manifest.json"
        report_path = base / "quality_findings.jsonl"
        report_path.write_text(REPORT_TEXT, encoding="utf-8")
        manifest = {
            "mode": "translation",
            "last_quality_findings_path": str(report_path),
            "last_check_summary": {
                "check_status": "ready_with_warnings",
                "writeback_gate": {
                    "decision": "allow",
                    "can_apply": True,
                    "blocker_count": 0,
                    "quality_blocker_count": 0,
                },
            },
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        with (
            mock.patch("gemini_translate_batch.require_manifest_mode"),
            mock.patch("gemini_translate_batch.require_manifest_project_match"),
        ):
            applied = persist_quality_acknowledgement(
                str(manifest_path),
                finding_ids=["f1"],
            )

        self.assertEqual(applied["manifest"]["quality_acknowledged_finding_ids"], ["f1"])
        self.assertEqual(applied["quality_gate"]["acknowledged_count"], 1)
        # The JSONL report itself is never rewritten.
        self.assertEqual(
            json.loads(report_path.read_text(encoding="utf-8").splitlines()[0]),
            FINDING_1,
        )
        updated = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(updated["quality_acknowledged_finding_ids"], ["f1"])
        self.assertEqual(updated["last_check_summary"]["quality_gate"]["acknowledged_count"], 1)

    def test_persist_quality_acknowledgement_rejects_project_mismatch(self):
        from foundation import cli_contract

        with mock.patch(
            "gemini_translate_batch.quality_acknowledge_command",
            side_effect=cli_contract.MachineContractError(
                "manifest project does not match the active project",
                code_name="MANIFEST_PROJECT_MISMATCH",
                suggested_action="select_matching_project_or_manifest",
            ),
        ):
            with self.assertRaises(ValueError) as raised:
                persist_quality_acknowledgement(
                    "C:/other/manifest.json",
                    finding_ids=["f1"],
                )
        self.assertIn("does not match the active project", str(raised.exception))

    def test_filter_by_rule_file_and_severity(self):
        items = [
            normalize_quality_finding(FINDING_1),
            normalize_quality_finding(FINDING_2),
        ]

        self.assertEqual(
            [item.item_id for item in filter_quality_items(items, reason_code="quality.renpy.wait_tag_inside_cjk")],
            ["item-2"],
        )
        self.assertEqual(
            [item.item_id for item in filter_quality_items(items, file_text="day1")],
            ["item-2"],
        )
        self.assertEqual(
            [item.item_id for item in filter_quality_items(items, min_severity="high")],
            ["item-2"],
        )


if __name__ == "__main__":
    unittest.main()
