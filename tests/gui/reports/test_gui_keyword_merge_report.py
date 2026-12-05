import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from quality_review import keyword_glossary_merge as merge_mod
from foundation.project_asset_paths import canonical_abs_path

from gui_qt.reports.keyword_merge_report import (
    KeywordCandidateSelection,
    KeywordReviewContext,
    format_keyword_candidate_selection,
    keyword_candidate_content_fingerprint,
    keyword_candidate_open_ready,
    keyword_merge_candidates_path_from_manifest,
    keyword_merge_ready,
    keyword_review_context_stale_reason,
    load_keyword_merge_context,
    read_keyword_candidate_snapshot,
    summarize_keyword_merge_result,
)
from gui_qt.user_copy import KEYWORD_CANDIDATE_COPY


class GuiKeywordMergeReportTests(unittest.TestCase):
    def _write_jsonl(self, path: str, rows: list[dict]) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def test_keyword_merge_ready_requires_candidates_and_glossary(self):
        ready, message = keyword_merge_ready(candidates_path="", glossary_path="")
        self.assertFalse(ready)
        self.assertIn("候选", message)

    def test_keyword_merge_candidates_path_from_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = os.path.join(tmp, "keyword_candidates.jsonl")
            self._write_jsonl(jsonl_path, [{"source": "A", "suggested_target": "甲"}])
            manifest = {
                "mode": "keyword_extraction",
                "keyword_export": {"jsonl_path": jsonl_path},
            }
            resolved = keyword_merge_candidates_path_from_manifest("", manifest)
            self.assertEqual(resolved, jsonl_path)

    def test_keyword_merge_candidates_path_ignores_non_keyword_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = os.path.join(tmp, "keyword_candidates.jsonl")
            self._write_jsonl(jsonl_path, [{"source": "A", "suggested_target": "甲"}])
            manifest = {
                "mode": "batch_translation",
                "keyword_export": {"jsonl_path": jsonl_path},
            }
            resolved = keyword_merge_candidates_path_from_manifest("", manifest)
            self.assertEqual(resolved, "")

    def test_non_keyword_manifest_with_path_ignores_sibling_candidates(self):
        """batch_translation + path must not enable merge via leftover sibling jsonl."""
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = os.path.join(tmp, "keyword_candidates.jsonl")
            self._write_jsonl(jsonl_path, [{"source": "A", "suggested_target": "甲"}])
            manifest_path = os.path.join(tmp, "manifest.json")
            with open(manifest_path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"mode": "batch_translation"}, ensure_ascii=False))
            manifest = {"mode": "batch_translation", "_manifest_path": manifest_path}
            resolved = keyword_merge_candidates_path_from_manifest(manifest_path, manifest)
            self.assertEqual(resolved, "")

    def test_keyword_merge_candidates_path_uses_sibling_without_export(self):
        """Lite manifests omit keyword_export; resolve via package sibling, not full JSON."""
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = os.path.join(tmp, "keyword_candidates.jsonl")
            self._write_jsonl(jsonl_path, [{"source": "A", "suggested_target": "甲"}])
            manifest_path = os.path.join(tmp, "manifest.json")
            # Oversized-looking payload without keyword_export (simulates lite reader).
            with open(manifest_path, "w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {"mode": "keyword_extraction", "chunks": [{"i": n} for n in range(50)]},
                        ensure_ascii=False,
                    )
                )
            lite = {"mode": "keyword_extraction", "_manifest_path": manifest_path}
            resolved = keyword_merge_candidates_path_from_manifest(manifest_path, lite)
            self.assertEqual(resolved, jsonl_path)
            # Path-only (no export field) still finds sibling quickly.
            resolved_path_only = keyword_merge_candidates_path_from_manifest(manifest_path, None)
            self.assertEqual(resolved_path_only, jsonl_path)

    def test_load_keyword_merge_context_builds_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = os.path.join(tmp, "keyword_candidates.jsonl")
            glossary_path = os.path.join(tmp, "glossary.json")
            with open(glossary_path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"preserve_terms": [], "normalize_map": {}}, ensure_ascii=False))
            self._write_jsonl(
                jsonl_path,
                [
                    {
                        "source": "Void Gate",
                        "suggested_target": "虚空门",
                        "category": "place",
                        "confidence": 0.9,
                    },
                    {
                        "source": "Start",
                        "suggested_target": "开始",
                        "category": "other",
                        "confidence": 0.95,
                        "evidence": "common.rpy menu label",
                    },
                ],
            )
            rows, candidates, resolved_glossary, _macro = load_keyword_merge_context(
                candidates_path=jsonl_path,
                config={},
                game_root=tmp,
                tool_root=tmp,
            )
            self.assertEqual(len(candidates), 2)
            self.assertEqual(
                canonical_abs_path(resolved_glossary),
                canonical_abs_path(glossary_path),
            )
            self.assertEqual(len(rows), 2)
            start_row = next(row for row in rows if row.candidate.get("source") == "Start")
            self.assertFalse(start_row.default_checked)

    def test_merge_selected_candidates_writes_only_checked_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = os.path.join(tmp, "keyword_candidates.jsonl")
            glossary_path = os.path.join(tmp, "glossary.json")
            with open(glossary_path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"preserve_terms": [], "normalize_map": {}}, ensure_ascii=False))
            rows_data = [
                {
                    "source": "Void Gate",
                    "suggested_target": "虚空门",
                    "category": "place",
                    "confidence": 0.9,
                },
                {
                    "source": "Crystal Key",
                    "suggested_target": "水晶钥匙",
                    "category": "item",
                    "confidence": 0.8,
                },
            ]
            self._write_jsonl(jsonl_path, rows_data)
            candidates = merge_mod.load_keyword_candidates_jsonl(jsonl_path)
            summary = merge_mod.merge_selected_candidates(
                candidates,
                {0},
                glossary_path,
                candidates_path=jsonl_path,
                dry_run=False,
            )
            with open(glossary_path, encoding="utf-8") as handle:
                data = json.loads(handle.read())
            self.assertEqual(summary.accepted, 1)
            self.assertIn("Void Gate", data["normalize_map"])
            self.assertNotIn("Crystal Key", data["normalize_map"])

    def test_overwrite_preview_and_disk_keep_the_other_case_variant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidates_path = root / "candidates.jsonl"
            glossary_path = root / "glossary.json"
            before = {
                "normalize_map": {"Credits": "鸣谢", "credits": "积分"},
                "case_sensitive": {"Credits": True},
            }
            glossary_path.write_text(json.dumps(before), encoding="utf-8")
            self._write_jsonl(candidates_path, [
                {"source": "credits", "suggested_target": "点数", "decision": "translate"},
            ])
            rows, candidates, resolved_glossary, _ = load_keyword_merge_context(
                candidates_path=str(candidates_path), config={}, game_root=tmp, tool_root=tmp,
            )
            row, = rows
            self.assertEqual(row.action.existing_target, "积分")
            self.assertIn("与现有 glossary 冲突：积分", row.warnings)
            summary = merge_mod.merge_selected_candidates(
                candidates, {0}, resolved_glossary, overwrite=True, backup=False,
            )
            self.assertEqual(summary.accepted, 1)
            self.assertEqual(json.loads(glossary_path.read_text(encoding="utf-8")), {
                **before, "preserve_terms": [], "non_translatable_exact": [],
                "normalize_map": {"Credits": "鸣谢", "credits": "点数"},
            })

    def test_case_sensitive_defaults_allow_new_variants_in_preview_and_on_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidates_path = root / "candidates.jsonl"
            glossary_path = root / "glossary.json"
            original = {"preserve_terms": ["US"], "non_translatable_exact": ["Badge"]}
            new_terms = {"us": "我们", "badge": "徽章"}
            self._write_jsonl(candidates_path, [
                {"source": source, "suggested_target": target, "decision": "translate"}
                for source, target in new_terms.items()
            ])
            for overwrite in (False, True):
                with self.subTest(overwrite=overwrite):
                    glossary_path.write_text(json.dumps(original), encoding="utf-8")
                    rows, candidates, resolved, _ = load_keyword_merge_context(
                        candidates_path=str(candidates_path), config={}, game_root=tmp, tool_root=tmp,
                    )
                    self.assertEqual([row.action.status for row in rows], ["accept", "accept"])
                    summary = merge_mod.merge_selected_candidates(
                        candidates, {0, 1}, resolved, overwrite=overwrite, backup=False,
                    )
                    self.assertEqual((summary.accepted, summary.overwritten), (2, 0))
                    self.assertEqual(json.loads(glossary_path.read_text(encoding="utf-8")),
                                     {**original, "normalize_map": new_terms})

    def test_summarize_keyword_merge_result_for_dry_run(self):
        summary = merge_mod.MergeSummary(
            candidates_read=2,
            accepted=1,
            dry_run=True,
            preview_lines=["+ normalize_map: A -> 甲"],
        )
        payload = summarize_keyword_merge_result(summary)
        self.assertEqual(payload["status"], "ready")
        self.assertIn("预览", payload["heading"])

    def test_load_keyword_merge_context_reports_corrupt_glossary(self):
        """Malformed glossary is a catchable ValueError, not a process exit."""
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = os.path.join(tmp, "keyword_candidates.jsonl")
            self._write_jsonl(jsonl_path, [{"source": "A", "suggested_target": "甲"}])
            glossary_path = os.path.join(tmp, "glossary.json")
            with open(glossary_path, "w", encoding="utf-8") as handle:
                handle.write("{not json}\n")
            with self.assertRaises(ValueError):
                load_keyword_merge_context(
                    candidates_path=jsonl_path,
                    config={"glossary_file": glossary_path},
                    game_root=tmp,
                    tool_root=tmp,
                )

    def test_keyword_candidate_open_ready_reports_each_restriction(self):
        ready, message = keyword_candidate_open_ready(
            running=False,
            game_root="C:/Games/Demo/work",
            project_ready=True,
        )
        self.assertTrue(ready)
        self.assertEqual(message, "")

        cases = (
            (True, "C:/Games/Demo/work", True, KEYWORD_CANDIDATE_COPY["open_running"]),
            (False, "", True, KEYWORD_CANDIDATE_COPY["open_no_project"]),
            (False, "C:/Games/Demo/work", False, KEYWORD_CANDIDATE_COPY["open_project_not_ready"]),
        )
        for running, game_root, project_ready, expected in cases:
            with self.subTest(message=expected):
                ready, message = keyword_candidate_open_ready(
                    running=running,
                    game_root=game_root,
                    project_ready=project_ready,
                )
                self.assertFalse(ready)
                self.assertEqual(message, expected)

    def test_format_keyword_candidate_selection_reports_context(self):
        selection = KeywordCandidateSelection(
            candidates_path="C:/tmp/keyword_candidates.jsonl",
            game_root="C:/Games/Demo/work",
            glossary_path="C:/Games/Demo/work/glossary.json",
            macro_path="",
            candidate_total=12,
            mergeable_total=9,
            source="external",
        )
        text = format_keyword_candidate_selection(selection)
        self.assertIn(KEYWORD_CANDIDATE_COPY["source_external"], text)
        self.assertIn(KEYWORD_CANDIDATE_COPY["format_name"], text)
        self.assertIn("C:/tmp/keyword_candidates.jsonl", text)
        self.assertIn("12 条（可审核 9 条）", text)
        self.assertIn("C:/Games/Demo/work/glossary.json", text)
        self.assertIn(KEYWORD_CANDIDATE_COPY["info_hint"], text)

    def test_format_keyword_candidate_selection_marks_missing_target(self):
        for source in ("extraction", "sync", "unknown-source"):
            with self.subTest(source=source):
                selection = KeywordCandidateSelection(
                    candidates_path="C:/tmp/keyword_candidates.jsonl",
                    game_root="C:/Games/Demo/work",
                    glossary_path="",
                    macro_path="",
                    candidate_total=1,
                    mergeable_total=1,
                    source=source,
                )
                text = format_keyword_candidate_selection(selection)
                self.assertIn("术语表目标：未配置", text)

    def test_read_keyword_candidate_snapshot_fingerprints_parsed_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = os.path.join(tmp, "keyword_candidates.jsonl")
            self._write_jsonl(jsonl_path, [{"source": "A", "suggested_target": "甲"}])
            snapshot = read_keyword_candidate_snapshot(jsonl_path)
            self.assertEqual(
                snapshot.fingerprint,
                hashlib.sha256(Path(jsonl_path).read_bytes()).hexdigest(),
            )
            self.assertEqual(
                snapshot.fingerprint,
                keyword_candidate_content_fingerprint(jsonl_path),
            )
            # Same text the fingerprint covers parses to the same records as the
            # path-based loader (no parse/fingerprint version skew).
            self.assertEqual(
                merge_mod.load_keyword_candidates_jsonl(jsonl_path, text=snapshot.text),
                merge_mod.load_keyword_candidates_jsonl(jsonl_path),
            )

            self._write_jsonl(jsonl_path, [{"source": "B", "suggested_target": "乙"}])
            self.assertNotEqual(
                keyword_candidate_content_fingerprint(jsonl_path),
                snapshot.fingerprint,
            )

    def test_read_keyword_candidate_snapshot_reports_unreadable_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "missing.jsonl")
            with self.assertRaises(ValueError):
                read_keyword_candidate_snapshot(missing)
            self.assertEqual(keyword_candidate_content_fingerprint(missing), "")
            self.assertEqual(keyword_candidate_content_fingerprint(""), "")

    def _review_context(self, **overrides) -> KeywordReviewContext:
        values = {
            "candidates_path": "",
            "fingerprint": "",
            "game_root": "",
            "glossary_path": "",
            "generation": 0,
        }
        values.update(overrides)
        return KeywordReviewContext(**values)

    def test_keyword_review_context_stale_reason_matches_live_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = os.path.join(tmp, "keyword_candidates.jsonl")
            self._write_jsonl(jsonl_path, [{"source": "A", "suggested_target": "甲"}])
            glossary_path = os.path.join(tmp, "glossary.json")
            fingerprint = keyword_candidate_content_fingerprint(jsonl_path)
            review = self._review_context(
                candidates_path=jsonl_path,
                fingerprint=fingerprint,
                game_root=tmp,
                glossary_path=glossary_path,
                generation=3,
            )
            current = self._review_context(
                candidates_path=jsonl_path,
                fingerprint=fingerprint,
                game_root=tmp,
                glossary_path=glossary_path,
                generation=3,
            )
            self.assertEqual(
                keyword_review_context_stale_reason(review, current),
                "",
            )

    def test_keyword_review_context_stale_reason_detects_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = os.path.join(tmp, "keyword_candidates.jsonl")
            self._write_jsonl(jsonl_path, [{"source": "A", "suggested_target": "甲"}])
            other_jsonl = os.path.join(tmp, "other.jsonl")
            self._write_jsonl(other_jsonl, [{"source": "B", "suggested_target": "乙"}])
            glossary_path = os.path.join(tmp, "glossary.json")
            other_root = os.path.join(tmp, "other")
            os.makedirs(other_root)
            fingerprint = keyword_candidate_content_fingerprint(jsonl_path)

            review = self._review_context(
                candidates_path=jsonl_path,
                fingerprint=fingerprint,
                game_root=tmp,
                glossary_path=glossary_path,
                generation=1,
            )

            cases = (
                (
                    "project switched",
                    self._review_context(
                        candidates_path=jsonl_path,
                        fingerprint=fingerprint,
                        game_root=other_root,
                        glossary_path=glossary_path,
                        generation=1,
                    ),
                    KEYWORD_CANDIDATE_COPY["stale_project"],
                ),
                (
                    "candidate switched",
                    self._review_context(
                        candidates_path=other_jsonl,
                        fingerprint=keyword_candidate_content_fingerprint(other_jsonl),
                        game_root=tmp,
                        glossary_path=glossary_path,
                        generation=2,
                    ),
                    KEYWORD_CANDIDATE_COPY["stale_selection"],
                ),
                (
                    "selection re-adopted",
                    self._review_context(
                        candidates_path=jsonl_path,
                        fingerprint=fingerprint,
                        game_root=tmp,
                        glossary_path=glossary_path,
                        generation=2,
                    ),
                    KEYWORD_CANDIDATE_COPY["stale_selection"],
                ),
                (
                    "glossary retargeted",
                    self._review_context(
                        candidates_path=jsonl_path,
                        fingerprint=fingerprint,
                        game_root=tmp,
                        glossary_path=os.path.join(other_root, "glossary.json"),
                        generation=1,
                    ),
                    KEYWORD_CANDIDATE_COPY["stale_glossary"],
                ),
                (
                    "content replaced",
                    self._review_context(
                        candidates_path=jsonl_path,
                        fingerprint="0" * 64,
                        game_root=tmp,
                        glossary_path=glossary_path,
                        generation=1,
                    ),
                    KEYWORD_CANDIDATE_COPY["stale_candidates"],
                ),
                (
                    "content unreadable",
                    self._review_context(
                        candidates_path=jsonl_path,
                        fingerprint="",
                        game_root=tmp,
                        glossary_path=glossary_path,
                        generation=1,
                    ),
                    KEYWORD_CANDIDATE_COPY["stale_candidates"],
                ),
            )
            for label, current, expected in cases:
                with self.subTest(case=label):
                    self.assertEqual(
                        keyword_review_context_stale_reason(review, current),
                        expected,
                    )

    def test_keyword_review_context_stale_reason_detects_removed_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = os.path.join(tmp, "keyword_candidates.jsonl")
            self._write_jsonl(jsonl_path, [{"source": "A", "suggested_target": "甲"}])
            glossary_path = os.path.join(tmp, "glossary.json")
            fingerprint = keyword_candidate_content_fingerprint(jsonl_path)
            review = self._review_context(
                candidates_path=jsonl_path,
                fingerprint=fingerprint,
                game_root=tmp,
                glossary_path=glossary_path,
                generation=1,
            )
            os.remove(jsonl_path)
            current = self._review_context(
                candidates_path=jsonl_path,
                fingerprint="",
                game_root=tmp,
                glossary_path=glossary_path,
                generation=2,
            )
            self.assertEqual(
                keyword_review_context_stale_reason(review, current),
                KEYWORD_CANDIDATE_COPY["stale_candidates"],
            )


if __name__ == "__main__":
    unittest.main()
