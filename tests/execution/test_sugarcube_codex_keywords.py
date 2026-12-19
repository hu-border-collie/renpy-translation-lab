"""Original codex fixture tests for structured SugarCube term export (#675)."""

from __future__ import annotations

from contextlib import ExitStack, redirect_stderr, redirect_stdout
from html import escape
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import gemini_translate_batch as batch
import translator_runtime as runtime
from engine_adapters.project_config import read_sugarcube_project_config
from quality_review import keyword_glossary_merge, translation_plan


def _build_codex_html() -> bytes:
    """Create an original Twine SugarCube 2.37.3 HTML with codex and outside passages."""
    passages = [
        (
            "1",
            "Harbor_Deck",
            "",
            "The crew checked the Rigs on the weather deck before departure.\n"
            "Harbor Master gave the signal for the evening tide.",
        ),
        (
            "2",
            "Shipyard",
            "",
            "Old hemp Rigs lay coiled beside the dry dock.\n"
            "Harbor Master inspected every rope twice.",
        ),
        (
            "3",
            "Codex_Index",
            "",
            "[[Amber Glass Vault->Codex_Amber_Vault]]\n"
            "[[Rigs|Codex_Rigs]]\n"
            "[[信标|Codex_Beacon_Place]]\n"
            "[[信标|Codex_Beacon_Gear]]\n"
            "[[Ghost Term|NoSuchPassage]]\n"
            '<<link "Dynamic Term" $next>><</link>>\n'
            "[[Return|Harbor_Deck]]",
        ),
        (
            "4",
            "Codex_Amber_Vault",
            "",
            "Amber Glass Vault\n"
            "A sealed cellar beneath the northern quay where old charts are kept dry.",
        ),
        (
            "5",
            "Codex_Rigs",
            "",
            "Rigs\n"
            "Rigs is short for Resonance Rigs, used to tune the harbor relay.\n"
            "Ordinary sailors rarely handle the frames without a guide.",
        ),
        (
            "6",
            "Codex_Beacon_Place",
            "",
            "信标\n"
            "位于外港礁石上的信号塔，在浓雾中为船只指引航道。",
        ),
        (
            "7",
            "Codex_Beacon_Gear",
            "",
            "信标\n"
            "可随身携带的便携光学器材，用于在浅滩标记临时停靠点。",
        ),
        (
            "8",
            "Codex_Trials",
            "",
            "潮汐试炼\n"
            "「潮汐试炼」与「灯阵试炼」互为别名。\n"
            "通过者可在港务厅登记领航资格。",
        ),
        (
            "9",
            "Codex_Unreviewed_Empty",
            "widget",
            "<<widget 'noop'>><</widget>>",
        ),
    ]
    nodes = "\n".join(
        f'<tw-passagedata pid="{pid}" name="{escape(name, quote=True)}" tags="{escape(tags, quote=True)}">'
        f"{escape(body, quote=False)}</tw-passagedata>"
        for pid, name, tags, body in passages
    )
    html = (
        "<!DOCTYPE html><html><head><meta charset=\"utf-8\"><title>Codex Fixture</title></head><body>\n"
        '<tw-storydata name="Codex Fixture" startnode="1" creator="Twine" creator-version="2.8.1" '
        'ifid="11111111-2222-4333-8444-555555555555" format="SugarCube" format-version="2.37.3" '
        'options="" hidden>\n'
        f"{nodes}\n"
        "</tw-storydata></body></html>\n"
    )
    return html.encode("utf-8")


class SugarCubeCodexKeywordTests(unittest.TestCase):
    def setUp(self) -> None:
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        self.source = self.root / "source.html"
        self.source.write_bytes(_build_codex_html())
        self.config_file = self.root / "translator_config.json"
        self.config = {
            "engine": "sugarcube",
            "game_root": str(self.root),
            "sugarcube": {
                "source_html": "source.html",
                "output_html": "build/zh.html",
                "codex_index_passages": ["Codex_Index"],
                "codex_entry_passages": ["Codex_Trials"],
            },
            "prepare": {"enabled": False},
        }
        self._save_config()
        saved = runtime.snapshot_runtime_config()
        stack.callback(runtime.apply_runtime_config, saved)
        stack.enter_context(mock.patch.object(runtime, "TRANSLATOR_CONFIG", str(self.config_file)))
        stack.enter_context(mock.patch.object(runtime, "load_config"))
        stack.enter_context(mock.patch.object(runtime, "_require_gemini_api_key"))
        stack.enter_context(mock.patch.object(runtime, "LOG_DIR", str(self.root / "logs")))
        stack.enter_context(mock.patch.object(runtime, "PROGRESS_LOG", str(self.root / "logs/progress.json")))
        stack.enter_context(mock.patch.object(batch, "create_batch_client", side_effect=AssertionError("offline")))

    def _save_config(self) -> None:
        self.config_file.write_text(json.dumps(self.config, ensure_ascii=False), encoding="utf-8")

    def _cli(self, *args: str) -> tuple[int, dict]:
        output, errors = StringIO(), StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            try:
                code = batch.main([*args, "--output", "json"])
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else 1
        try:
            return code, json.loads(output.getvalue())
        except json.JSONDecodeError as exc:
            self.fail(f"Expected JSON, got {output.getvalue()} / {errors.getvalue()} ({exc})")

    def _approve(self) -> None:
        package = self.root / "coverage"
        _, exported = self._cli("coverage-status", "--export-dir", str(package))
        self.assertTrue(exported["ok"], exported)
        path = package / "coverage_review_template.json"
        review = json.loads(path.read_text(encoding="utf-8"))
        review.update(
            status="human_reviewed",
            reviewer={"type": "human", "id": "fixture"},
            confirmed_at="2026-01-01T00:00:00Z",
        )
        path.write_text(json.dumps(review, ensure_ascii=False), encoding="utf-8")
        _, imported = self._cli("coverage-review-import", "--file", str(path))
        self.assertTrue(imported["ok"], imported)

    def test_codex_export_preserves_single_headword_aliases_homonyms_and_scope(self) -> None:
        candidates_path = self.root / "codex_candidates.jsonl"
        _, blocked = self._cli("sugarcube-keywords", "--codex-only", "--candidates-jsonl", str(candidates_path))
        self.assertFalse(blocked["ok"])
        self.assertFalse(candidates_path.exists())

        self._approve()
        _, exported = self._cli("sugarcube-keywords", "--codex-only", "--candidates-jsonl", str(candidates_path))
        self.assertTrue(exported["ok"], exported)
        self.assertEqual(exported["status"], "screened")
        result = exported["result"]
        self.assertEqual(result["mode"], "codex")
        self.assertEqual(result["entry_count"], 5)
        self.assertEqual(result["unresolved_target_count"], 2)
        unresolved_labels = {row["label"] for row in result["unresolved_targets"]}
        self.assertTrue(any("Ghost Term" in label for label in unresolved_labels))
        self.assertTrue(any("Dynamic Term" in label for label in unresolved_labels))

        rows = [json.loads(line) for line in candidates_path.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            self.assertEqual(row["decision"], "pending")
            self.assertEqual(row["suggested_target"], "")
            self.assertEqual(row["candidate_origin"], "sugarcube_codex")
            self.assertTrue(row["entry_id"].startswith("sugarcube:codex:passage:"))
            passage_names = {loc["passage_name"] for loc in row["source_locations"]}
            self.assertNotIn("Harbor_Deck", passage_names)
            self.assertNotIn("Shipyard", passage_names)

        sources = [row["source"] for row in rows]
        self.assertIn("Amber Glass Vault", sources)
        self.assertIn("Rigs", sources)
        self.assertIn("Resonance Rigs", sources)
        self.assertIn("潮汐试炼", sources)
        self.assertIn("灯阵试炼", sources)
        self.assertNotIn("Harbor Master", sources)
        self.assertNotIn("Ghost Term", sources)
        self.assertNotIn("Dynamic Term", sources)
        self.assertNotIn("Return", sources)
        self.assertNotIn("Ordinary", sources)
        self.assertNotIn("sailors", sources)

        # Single-occurrence multi-word headword is preserved with entry location.
        amber = next(row for row in rows if row["source"] == "Amber Glass Vault")
        self.assertEqual(amber["term_role"], "headword")
        self.assertEqual(amber["entry_scope"]["passage_name"], "Codex_Amber_Vault")

        # Rigs / Resonance Rigs explicit alias relation stays strictly inside Codex_Rigs.
        rigs = next(row for row in rows if row["source"] == "Rigs")
        resonance = next(row for row in rows if row["source"] == "Resonance Rigs")
        self.assertEqual(rigs["entry_id"], resonance["entry_id"])
        self.assertEqual(rigs["entry_scope"]["passage_name"], "Codex_Rigs")
        # Verify exact relation direction: Rigs is short_for Resonance Rigs.
        self.assertTrue(
            any(
                rel["related_term"] == "Resonance Rigs" and rel["relation"] == "short_for"
                for rel in rigs["alias_relations"]
            ),
            rigs["alias_relations"],
        )
        self.assertTrue(
            any(
                rel["related_term"] == "Rigs" and rel["relation"] == "full_name_of"
                for rel in resonance["alias_relations"]
            ),
            resonance["alias_relations"],
        )
        self.assertNotIn("weather deck", rigs["evidence"])
        self.assertNotIn("Old hemp", rigs["evidence"])

        # Two homonymous 信标 entries remain separate with distinct entry_id and context.
        beacons = [row for row in rows if row["source"] == "信标"]
        self.assertEqual(len(beacons), 2)
        self.assertEqual(len({row["entry_id"] for row in beacons}), 2)
        beacon_passages = {row["entry_scope"]["passage_name"] for row in beacons}
        self.assertEqual(beacon_passages, {"Codex_Beacon_Place", "Codex_Beacon_Gear"})
        by_passage = {row["entry_scope"]["passage_name"]: row for row in beacons}
        self.assertIn("信号塔", by_passage["Codex_Beacon_Place"]["evidence"])
        self.assertIn("便携光学器材", by_passage["Codex_Beacon_Gear"]["evidence"])

        # Mutual equivalent Chinese full names are both preserved with symmetric evidence.
        tidal = next(row for row in rows if row["source"] == "潮汐试炼")
        lantern = next(row for row in rows if row["source"] == "灯阵试炼")
        self.assertEqual(tidal["entry_id"], lantern["entry_id"])
        self.assertTrue(
            any(
                rel["related_term"] == "灯阵试炼" and rel["relation"] == "equivalent_alias"
                for rel in tidal["alias_relations"]
            )
        )
        self.assertTrue(
            any(
                rel["related_term"] == "潮汐试炼" and rel["relation"] == "equivalent_alias"
                for rel in lantern["alias_relations"]
            )
        )

        # Existing output path is refused.
        _, duplicate_out = self._cli("sugarcube-keywords", "--codex-only", "--candidates-jsonl", str(candidates_path))
        self.assertFalse(duplicate_out["ok"])

        # Glossary stays untouched for pending rows and for dry-run preview after review.
        glossary_path = self.root / "glossary.json"
        original_glossary = json.dumps({"normalize_map": {"Existing": "已有"}}, ensure_ascii=False, indent=2) + "\n"
        glossary_path.write_text(original_glossary, encoding="utf-8")
        before = glossary_path.read_bytes()

        _, pending_merge = self._cli("merge-keywords-to-glossary", str(candidates_path), "--yes")
        self.assertTrue(pending_merge["ok"], pending_merge)
        self.assertEqual(glossary_path.read_bytes(), before)

        for row in rows:
            if row["source"] in {"Rigs", "Resonance Rigs"}:
                row.update(decision="translate", suggested_target="共鸣机架")
            elif row["source"] in {"潮汐试炼", "灯阵试炼"}:
                row.update(decision="translate", suggested_target="潮汐试炼")
            elif row["source"] == "信标" and row["entry_scope"]["passage_name"] == "Codex_Beacon_Place":
                row.update(decision="translate", suggested_target="航道信标塔")
            elif row["source"] == "信标" and row["entry_scope"]["passage_name"] == "Codex_Beacon_Gear":
                row.update(decision="translate", suggested_target="便携信标")
        candidates_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

        merge_rows = keyword_glossary_merge.build_candidate_merge_rows(
            rows, keyword_glossary_merge.load_glossary_file(str(glossary_path)),
        )
        beacon_merge_rows = [mr for mr in merge_rows if mr.action.source == "信标"]
        self.assertEqual(len(beacon_merge_rows), 2)
        for mr in beacon_merge_rows:
            self.assertTrue(any("同名多条目" in warning for warning in mr.warnings), mr.warnings)

        _, dry_run = self._cli("merge-keywords-to-glossary", str(candidates_path), "--yes", "--dry-run")
        self.assertTrue(dry_run["ok"], dry_run)
        self.assertIn("同名多条目", json.dumps(dry_run, ensure_ascii=False))
        self.assertEqual(glossary_path.read_bytes(), before)

        # Merge only the reviewed alias pairs into glossary and confirm #641 lookup hits both spellings.
        reviewed_only = self.root / "codex_reviewed_aliases.jsonl"
        selected = [row for row in rows if row["source"] in {"Rigs", "Resonance Rigs", "潮汐试炼", "灯阵试炼"}]
        reviewed_only.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected),
            encoding="utf-8",
        )
        _, merged = self._cli("merge-keywords-to-glossary", str(reviewed_only), "--yes")
        self.assertTrue(merged["ok"], merged)
        saved_glossary = json.loads(glossary_path.read_text(encoding="utf-8"))
        self.assertEqual(saved_glossary["normalize_map"]["Rigs"], "共鸣机架")
        self.assertEqual(saved_glossary["normalize_map"]["Resonance Rigs"], "共鸣机架")
        self.assertEqual(saved_glossary["normalize_map"]["潮汐试炼"], "潮汐试炼")
        self.assertEqual(saved_glossary["normalize_map"]["灯阵试炼"], "潮汐试炼")
        self.assertEqual(len(list(self.root.glob("glossary.json.bak*"))), 1)

        hits = translation_plan.retrieve_lexical_glossary_hits(
            [{"text": "Check the Resonance Rigs before the Rigs go offline."}],
            **keyword_glossary_merge.normalize_glossary_data(saved_glossary),
        )
        matched_sources = {hit["source"] for hit in hits}
        self.assertIn("Rigs", matched_sources)
        self.assertIn("Resonance Rigs", matched_sources)

    def test_cli_codex_selectors_override_config_and_validate_errors(self) -> None:
        self._approve()
        out = self.root / "direct_entry.jsonl"
        _, exported = self._cli(
            "sugarcube-keywords", "--codex-entry", "Codex_Trials", "--candidates-jsonl", str(out),
        )
        self.assertTrue(exported["ok"], exported)
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual({row["source"] for row in rows}, {"潮汐试炼", "灯阵试炼"})

        _, unknown = self._cli(
            "sugarcube-keywords", "--codex-entry", "NoSuchEntry", "--candidates-jsonl", str(self.root / "bad.jsonl"),
        )
        self.assertFalse(unknown["ok"])

        self.config["sugarcube"]["codex_index_passages"] = []
        self.config["sugarcube"]["codex_entry_passages"] = []
        self._save_config()
        _, empty_scope = self._cli(
            "sugarcube-keywords", "--codex-only", "--candidates-jsonl", str(self.root / "empty.jsonl"),
        )
        self.assertFalse(empty_scope["ok"])

    def test_codex_edge_cases_index_label_macro_link_and_alias_forms(self) -> None:
        passages = [
            (
                "1",
                "Codex_Alt_Index",
                "",
                "[[Short Vault->Codex_Vault_Entry]]\n"
                '<<link "Relay Frame">><<goto "Codex_Relay_Entry">><</link>>\n'
                '<<link "Unresolved Goto">><<goto $dynamic>><</link>>',
            ),
            (
                "2",
                "Codex_Vault_Entry",
                "",
                "<h2>Amber Glass Vault</h2>\n"
                "Aliases: Old Vault, North Cellar",
            ),
            (
                "3",
                "Codex_Relay_Entry",
                "",
                "Rigs\n"
                "Rigs, short for Resonance Rigs, are used on the outer pier.",
            ),
            (
                "4",
                "Codex_CN_Alias_Entry",
                "",
                "潮汐试炼\n"
                "潮汐试炼，又称灯阵试炼，是外港的年度考验。\n"
                "别名：潮试 / 观潮考",
            ),
        ]
        nodes = "\n".join(
            f'<tw-passagedata pid="{pid}" name="{escape(name, quote=True)}" tags="">'
            f"{escape(body, quote=False)}</tw-passagedata>"
            for pid, name, _tags, body in passages
        )
        html = (
            "<!DOCTYPE html><html><head><meta charset=\"utf-8\"></head><body>\n"
            '<tw-storydata name="Edge Fixture" startnode="1" creator="Twine" creator-version="2.8.1" '
            'ifid="aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee" format="SugarCube" format-version="2.37.3" '
            'options="" hidden>\n'
            f"{nodes}\n"
            "</tw-storydata></body></html>\n"
        )
        self.source.write_bytes(html.encode("utf-8"))
        self.config["sugarcube"]["codex_index_passages"] = ["Codex_Alt_Index"]
        self.config["sugarcube"]["codex_entry_passages"] = ["Codex_CN_Alias_Entry"]
        self._save_config()
        self._approve()

        out = self.root / "edge_codex.jsonl"
        _, exported = self._cli("sugarcube-keywords", "--codex-only", "--candidates-jsonl", str(out))
        self.assertTrue(exported["ok"], exported)
        result = exported["result"]
        self.assertEqual(result["entry_count"], 3)
        self.assertTrue(any(row["label"] == "Unresolved Goto" for row in result["unresolved_targets"]))

        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        by_source = {row["source"]: row for row in rows}

        # Index display label differing from entry heading produces symmetric relation.
        self.assertIn("Short Vault", by_source)
        self.assertIn("Amber Glass Vault", by_source)
        self.assertTrue(any(
            rel["related_term"] == "Amber Glass Vault" and rel["relation"] == "index_label_of"
            for rel in by_source["Short Vault"]["alias_relations"]
        ))
        self.assertTrue(any(
            rel["related_term"] == "Short Vault" and rel["relation"] == "entry_headword_of"
            for rel in by_source["Amber Glass Vault"]["alias_relations"]
        ))

        # English Aliases: field line.
        for alias in ("Old Vault", "North Cellar"):
            self.assertIn(alias, by_source)
            self.assertTrue(any(
                rel["related_term"] == "Amber Glass Vault" and rel["relation"] == "equivalent_alias"
                for rel in by_source[alias]["alias_relations"]
            ))

        # Static <<link>><<goto>> discovers target and records label relation; comma short-for works.
        self.assertIn("Relay Frame", by_source)
        self.assertIn("Rigs", by_source)
        self.assertIn("Resonance Rigs", by_source)
        self.assertTrue(any(
            rel["related_term"] == "Rigs" and rel["relation"] == "index_label_of"
            for rel in by_source["Relay Frame"]["alias_relations"]
        ))
        self.assertTrue(any(
            rel["related_term"] == "Resonance Rigs" and rel["relation"] == "short_for"
            for rel in by_source["Rigs"]["alias_relations"]
        ))

        # Unquoted Chinese inline alias and 别名： field line.
        for alias in ("灯阵试炼", "潮试", "观潮考"):
            self.assertIn(alias, by_source)
            self.assertTrue(any(
                rel["related_term"] == "潮汐试炼" and rel["relation"] == "equivalent_alias"
                for rel in by_source[alias]["alias_relations"]
            ))

    def test_codex_config_validation_rejects_bad_entries(self) -> None:
        for bad in ("Codex_Index", [""], ["Codex_Index", " Codex_Index "], [123]):
            with self.subTest(bad=bad):
                cfg = {
                    **self.config,
                    "sugarcube": {**self.config["sugarcube"], "codex_index_passages": bad},
                }
                with self.assertRaisesRegex(ValueError, "codex_index_passages"):
                    read_sugarcube_project_config(cfg, self.config_file)


if __name__ == "__main__":
    unittest.main()
