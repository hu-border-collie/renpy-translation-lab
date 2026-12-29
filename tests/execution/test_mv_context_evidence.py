"""Original synthetic fixtures and contract tests for Issue #742 (MV context evidence)."""
from __future__ import annotations

from contextlib import ExitStack, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from context_engine import advanced_context, prompt_context
from engine_adapters import mv_context_evidence as ev
from execution import mv_preprocessing as mv
from execution.mv_sync import live_material_identity, material_identity, require_material_fresh
from quality_review import translation_core, translation_plan, translation_quality
import gemini_translate_batch as batch
import translator_runtime as runtime
from tests.support.mv_project import make_mv_project, review_mv_project


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _msg_cmds(lines: list[str], *, face_name: str = "", face_index: int = 0, indent: int = 0) -> list[dict]:
    cmds = [{"code": 101, "indent": indent, "parameters": [face_name, face_index, 0, 2]}]
    for line in lines:
        cmds.append({"code": 401, "indent": indent, "parameters": [line]})
    return cmds


def _make_synthetic_map(*, events: list[dict | None], display_name: str = "") -> dict:
    return {
        "autoplayBgm": False,
        "autoplayBgs": False,
        "battleback1Name": "",
        "battleback2Name": "",
        "bgm": {"name": "", "pan": 0, "pitch": 100, "volume": 90},
        "bgs": {"name": "", "pan": 0, "pitch": 100, "volume": 90},
        "disableDashing": False,
        "displayName": display_name,
        "encounterList": [],
        "encounterStep": 30,
        "height": 10,
        "note": "",
        "parallaxLoopX": False,
        "parallaxLoopY": False,
        "parallaxName": "",
        "parallaxShow": True,
        "parallaxSx": 0,
        "parallaxSy": 0,
        "scrollType": 0,
        "specifyBattleback": False,
        "tilesetId": 1,
        "width": 10,
        "data": [],
        "events": events,
    }


def _make_event(event_id: int, pages_commands: list[list[dict]], *, name: str = "") -> dict:
    pages = []
    for cmds in pages_commands:
        pages.append({
            "conditions": {
                "actorId": 1, "actorValid": False,
                "itemId": 1, "itemValid": False,
                "selfSwitchCh": "A", "selfSwitchValid": False,
                "switch1Id": 1, "switch1Valid": False,
                "switch2Id": 1, "switch2Valid": False,
                "variableId": 1, "variableValid": False, "variableValue": 0,
            },
            "directionFix": False,
            "image": {"characterIndex": 0, "characterName": "", "direction": 2, "pattern": 1, "tileId": 0},
            "list": [*cmds, {"code": 0, "indent": 0, "parameters": []}],
            "moveFrequency": 3,
            "moveRoute": {"list": [{"code": 0, "parameters": []}], "repeat": True, "skippable": False, "wait": False},
            "moveSpeed": 3,
            "moveType": 0,
            "priorityType": 0,
            "stepAnime": False,
            "through": False,
            "trigger": 0,
            "walkAnime": True,
        })
    return {"id": event_id, "name": name or f"EV{event_id:03d}", "note": "", "pages": pages, "x": 1, "y": 1}


class MvContextEvidenceUnitTests(unittest.TestCase):
    def test_target_visible_duplicates_exclude_source_but_keep_bilingual_memory(self):
        summary = ev.summarize_target_metadata([{"text": r"\C[1]Found \V[2]"}])
        same = {"source_id": "same", "source_text": r"\C[3]Found \V[2]"}
        other = {"source_id": "other", "source_text": r"Found \V[3]"}
        hits, diag = ev.postprocess_mv_hits([same, other], summary, top_k=1)
        self.assertEqual([h["source_id"] for h in hits], ["other"])
        self.assertEqual(diag["dedup_dropped_count"], 1)
        memory = dict(same, memory_id="same", translated_text=r"找到 \V[2]")
        hits, _ = ev.postprocess_mv_hits([memory], summary)
        self.assertEqual(hits[0]["translated_text"], memory["translated_text"])

    def test_only_budgeted_evidence_can_trigger_retrieved_name_blocker(self):
        settings = SimpleNamespace(query_identity=lambda: None, model="test",
                                   native_document_task_type="test", output_dimension=3)
        snapshot = SimpleNamespace(context_metadata=SimpleNamespace(act_order=("first", "last")))
        raw = [
            dict(source_id="a", source_text="A clue.", act="first"),
            dict(source_id="b", source_text="The heir.", act="last", speaker_name="Cedric"),
        ]
        for budget, expected in ((7, 0), (8, 1)):
            rt = SimpleNamespace(SYNC_SOURCE_INDEX_TOP_K=2, SYNC_SOURCE_INDEX_MIN_SIMILARITY=0.1,
                                 SYNC_SOURCE_INDEX_CHAR_LIMIT=100, get_sync_source_index_char_budget=lambda: budget)
            with mock.patch.object(advanced_context, "retrieve_source_hits_compatible", return_value=(raw, {})):
                hits, stats = mv._run_mv_search(
                    rt, None, [], settings, "query", "source", batch=False, snapshot=snapshot,
                    occurrence_by_id={}, target_summary={"act": "first"},
                )
            diag = stats["mv_context_diagnostics"]
            self.assertEqual([d["id"] for d in diag["kept_hit_scopes"]], [h["source_id"] for h in hits])
            self.assertEqual(diag["later_act_hit_count"], expected)
            self.assertEqual(diag["cross_act_spoiler_risk"], bool(expected))
            self.assertEqual(stats["source_context_budget_dropped_count"], 1 - expected)
            self.assertTrue(stats["source_context_budget_exhausted"])
            manifest = {"chunks": [{"items": [{"id": "t"}], "source_index_stats": stats}]}
            findings = ev.audit_mv_epistemic_leakage(
                [{"item_id": "t", "source": "Who?", "translation": "Cedric", "file": "sample", "line": 1}],
                manifest=manifest, policy={"enabled": True, "rules": {"mv_epistemic_leak": "blocker"}},
            )
            self.assertEqual([f["disposition"] for f in findings], ["blocker"] * expected)

    def test_visible_text_key_strips_display_codes_and_preserves_semantic_placeholders(self):
        # Display-only differences collapse to the exact same dedup key.
        v1, k1 = ev.mv_visible_text_key(r"\C[2]\I[5]Open Archive\!", message_styles=True)
        v2, k2 = ev.mv_visible_text_key(r"\pop[2]\C[6]\{Open Archive\}", message_styles=True)
        self.assertEqual(v1, "Open Archive")
        self.assertEqual(v2, "Open Archive")
        self.assertEqual(k1, k2)

        # Semantic placeholders (\V[n], \N[n], \P[n], \G, %1/%2) MUST remain distinct.
        _, var1 = ev.mv_visible_text_key(r"\C[2]You found \V[1] shards.")
        _, var2 = ev.mv_visible_text_key(r"\C[6]You found \V[2] shards.")
        self.assertNotEqual(var1, var2)

        _, actor1 = ev.mv_visible_text_key(r"Talk to \N[1].")
        _, actor2 = ev.mv_visible_text_key(r"Talk to \N[2].")
        self.assertNotEqual(actor1, actor2)

        _, party1 = ev.mv_visible_text_key(r"Lead: \P[1]")
        _, party2 = ev.mv_visible_text_key(r"Lead: \P[2]")
        self.assertNotEqual(party1, party2)

        _, fmt1 = ev.mv_visible_text_key("%1 recovered HP!", text_role="system_message")
        _, fmt2 = ev.mv_visible_text_key("%2 recovered HP!", text_role="system_message")
        self.assertNotEqual(fmt1, fmt2)

        _, gold = ev.mv_visible_text_key(r"Cost: 50\G")
        _, plain = ev.mv_visible_text_key("Cost: 50")
        self.assertNotEqual(gold, plain)

    def test_classify_hit_relation_never_guesses_from_map_numbers(self):
        target = {
            "file_rel_path": "data/Map001.json",
            "block_name": "map:data/Map001.json:event:1:page:0",
            "act": "unknown",
            "route": "unknown",
        }
        other_map = {
            "file_rel_path": "data/Map012.json",
            "block_name": "map:data/Map012.json:event:9:page:0",
            "act": "unknown",
            "route": "unknown",
        }
        self.assertEqual(ev.classify_hit_relation(target, other_map, act_order=("act1", "act2")), "timeline_unknown")

        act1 = {**target, "act": "act1", "route": "main"}
        act3 = {**other_map, "act": "act3", "route": "main"}
        self.assertEqual(ev.classify_hit_relation(act1, act3, act_order=("act1", "act2", "act3")), "later_act")
        self.assertEqual(ev.classify_hit_relation(act3, act1, act_order=("act1", "act2", "act3")), "earlier_act")
        self.assertEqual(ev.classify_hit_relation(act1, act3, act_order=()), "cross_act")

        other_route = {**act1, "route": "rebel"}
        self.assertEqual(ev.classify_hit_relation(act1, other_route, act_order=("act1", "act3")), "other_route")

    def test_read_context_metadata_rejects_forbidden_sole_evidence_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ctx.json"
            for bad_source in ("map_number_only", "face_id_only", "popup_id_only", "heuristic_guess"):
                _write_json(path, {
                    "schema_version": 1,
                    "engine": "rpgmaker_mv",
                    "source_files": {"data/Map001.json": "a" * 64},
                    "entries": [{
                        "file_rel_path": "data/Map001.json",
                        "event_id": 1,
                        "act": "act1",
                        "evidence": {"source": bad_source},
                    }],
                })
                with self.assertRaisesRegex(ValueError, "forbidden sole evidence source"):
                    ev.read_context_metadata(path)

    def test_mv_system_instruction_and_prompt_formatting_separate_layers(self):
        sys_prompt = translation_core.build_canonical_translation_system_instruction(
            [], engine="rpgmaker_mv"
        )
        self.assertIn("TARGET", sys_prompt)
        self.assertIn("CONTEXT BEFORE / BETWEEN / AFTER", sys_prompt)
        self.assertIn("RELATED PROJECT CONTEXT", sys_prompt)
        self.assertIn("unknown", sys_prompt)
        self.assertIn("speaker_id", sys_prompt)
        self.assertIn("NEVER leak future plot outcomes", sys_prompt)

        hits = [{
            "engine": "rpgmaker_mv",
            "file_rel_path": "data/Map003.json",
            "json_path": ["events", 2, "pages", 0, "list", 1, "parameters", 0],
            "score": 0.91,
            "source_text": r"\C[2]Prince Cedric betrays the tower.",
            "mv_scope": "later_act",
            "content_role": "narrative",
            "act": "act3",
            "segment": "finale",
            "route": "main",
            "speaker_id": "cedric_act3",
            "speaker_name": "Prince Cedric",
            "evidence_source": "script_audit",
            "cross_act_warning": True,
        }]
        block = prompt_context.format_source_hits_block(hits)
        self.assertIn("data/Map003.json::[", block)
        self.assertIn("Source excerpt: \\C[2]Prince Cedric betrays the tower.", block)
        self.assertIn("Provenance: scope=later_act | role=narrative | act=act3", block)
        self.assertIn("speaker=Prince Cedric (id=cedric_act3)", block)
        self.assertIn("Boundary: cross-scene reference only", block)

        neighbor = {
            "text": "The gate is locked.",
            "speaker_id": "ren_archivist",
            "speaker_name": "Ren",
            "mv_context": {
                "content_role": "narrative",
                "narrative_evidence": {
                    "act": "act1",
                    "segment": "prologue",
                    "route": "main",
                    "speaker_id": "ren_archivist",
                    "speaker_name": "Ren",
                    "evidence_source": "script_audit",
                },
            },
        }
        rendered = translation_core.format_context_block([neighbor])
        self.assertIn("[LOCAL neighbor | role=narrative | speaker=Ren (id=ren_archivist)", rendered)
        self.assertIn("act=act1 | segment=prologue | route=main | evidence=script_audit]", rendered)


class MvContextEvidenceIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.file, self.config, _ = make_mv_project(self.root)
        self.source = self.root / "source"
        self.target = self.root / "target"
        saved = runtime.snapshot_runtime_config()
        self.stack.callback(runtime.apply_runtime_config, saved)
        batch_saved = {k: v for k, v in vars(batch).items() if k.upper() == k}
        self.stack.callback(vars(batch).update, batch_saved)
        self.stack.enter_context(redirect_stdout(io.StringIO()))
        self.stack.enter_context(mock.patch.object(runtime, "TRANSLATOR_CONFIG", str(self.file)))
        self.stack.enter_context(mock.patch.object(runtime, "load_config"))
        self.stack.enter_context(mock.patch.object(runtime, "LOG_DIR", str(self.root / "logs")))
        self.stack.enter_context(mock.patch.object(batch, "SYNC_RUNS_DIR", str(self.root / "sync-runs")))
        self._build_synthetic_maps()

    def _build_synthetic_maps(self):
        # Map001: Act 1 Prologue + Mixed menu/narrative event + same-name character Ren (archivist)
        map1 = _make_synthetic_map(
            display_name="Old Shrine",
            events=[
                None,
                _make_event(1, [[
                    *_msg_cmds([r"\pop[1]The lantern flickers beside the stranger."], face_name="FaceA", face_index=3),
                    *_msg_cmds([r"Stranger, do you know who built this shrine?"], face_name="FaceB", face_index=1),
                ]], name="Prologue"),
                _make_event(2, [[
                    *_msg_cmds([r"\C[2]【Camp Menu】"]),
                    {"code": 102, "indent": 0, "parameters": [
                        [r"\C[1]Save", r"\C[1]Status", r"\C[1]Cancel"], 2, 0, 2, 0,
                    ]},
                    {"code": 402, "indent": 0, "parameters": [0, r"\C[1]Save"]},
                    *_msg_cmds([r"Wait—did you hear footsteps behind the shrine?"]),
                    {"code": 402, "indent": 0, "parameters": [1, r"\C[1]Status"]},
                    {"code": 402, "indent": 0, "parameters": [2, r"\C[1]Cancel"]},
                    {"code": 404, "indent": 0, "parameters": []},
                ]], name="MixedMenuEvent"),
                _make_event(3, [[
                    *_msg_cmds([r"\C[2]Open Archive"]),
                    *_msg_cmds([r"\C[6]\I[12]Open Archive"]),
                    *_msg_cmds([r"\C[2]You found \V[1] shards."]),
                    *_msg_cmds([r"\C[6]You found \V[2] shards."]),
                ]], name="DedupCheck"),
            ],
        )
        # Map002: Multi-route split (Guild route vs Rebel route) + same-name character Ren (automaton)
        map2 = _make_synthetic_map(
            events=[
                None,
                _make_event(1, [[
                    *_msg_cmds(["The guild seal opens the vault."]),
                ]], name="GuildRoute"),
                _make_event(2, [[
                    *_msg_cmds(["The rebel flare marks the bridge."]),
                ]], name="RebelRoute"),
            ],
        )
        # Map003: Act 3 Finale revealing Stranger is Prince Cedric + tower destruction outcome
        map3 = _make_synthetic_map(
            events=[
                None,
                _make_event(1, [[
                    *_msg_cmds(["So the stranger from the shrine was Prince Cedric all along."]),
                    *_msg_cmds(["He will burn the northern tower tonight."]),
                ]], name="Finale"),
            ],
        )
        for root in (self.source, self.target):
            _write_json(root / "data/Map001.json", map1)
            _write_json(root / "data/Map002.json", map2)
            _write_json(root / "data/Map003.json", map3)
        self.config["rpgmaker_mv"]["display_fields"] = ["map_display_name"]
        self.file.write_text(json.dumps(self.config), encoding="utf-8")
        runtime.load_translator_settings()
        batch.load_batch_settings()
        self.snapshot = review_mv_project(self.config, self.file)

    def _source_digests(self) -> dict[str, str]:
        return {
            rel: _sha256_file(self.source / rel)
            for rel in ("data/Map001.json", "data/Map002.json", "data/Map003.json")
        }

    def _write_metadata_file(self) -> Path:
        meta_path = self.root / "context_metadata.json"
        _write_json(meta_path, {
            "schema_version": 1,
            "engine": "rpgmaker_mv",
            "source_files": self._source_digests(),
            "act_order": ["act1", "act2", "act3"],
            "entries": [
                {
                    "file_rel_path": "data/Map001.json",
                    "event_id": 1,
                    "act": "act1",
                    "segment": "prologue",
                    "route": "main",
                    "speaker": {"speaker_id": "ren_archivist", "name": "Ren", "role": "archivist"},
                    "evidence": {"source": "synthetic_script_table"},
                },
                {
                    "file_rel_path": "data/Map002.json",
                    "event_id": 1,
                    "act": "act2",
                    "segment": "guild_hall",
                    "route": "route_a",
                    "speaker": {"speaker_id": "ren_automaton", "name": "Ren", "role": "automaton"},
                    "evidence": {"source": "synthetic_script_table"},
                },
                {
                    "file_rel_path": "data/Map002.json",
                    "event_id": 2,
                    "act": "act2",
                    "segment": "bridge",
                    "route": "route_b",
                    "evidence": {"source": "synthetic_script_table"},
                },
                {
                    "file_rel_path": "data/Map003.json",
                    "event_id": 1,
                    "act": "act3",
                    "segment": "finale",
                    "route": "main",
                    "speaker": {"speaker_id": "cedric_act3", "name": "Prince Cedric", "role": "heir"},
                    "evidence": {"source": "synthetic_script_table"},
                },
            ],
            "epistemic_guards": [
                {
                    "guard_id": "stranger_identity",
                    "kind": "identity",
                    "forbidden_terms": ["Prince Cedric", "赛德里克王子"],
                    "source_act": "act3",
                    "blocked_before_acts": ["act1", "act2"],
                    "evidence": {"source": "synthetic_spoiler_audit"},
                    "note": "Stranger's royal identity is unrevealed until act3.",
                },
                {
                    "guard_id": "tower_outcome",
                    "kind": "outcome",
                    "forbidden_terms": ["烧毁北塔"],
                    "source_act": "act3",
                    "blocked_before_acts": ["act1"],
                    "evidence": {"source": "synthetic_spoiler_audit"},
                },
            ],
        })
        return meta_path

    def test_menu_and_title_skip_queries_but_mixed_chunks_keep_dialogue(self):
        snap = self.snapshot
        rows = mv._enriched_occurrence_map(snap)
        def item(role):
            unit = next(r.unit for r in rows.values() if r.unit.metadata["mv_content_role"] == role)
            return {"id": unit.id, "text": unit.source_text}

        ui = [item("menu"), item("title")]
        with (
            mock.patch.object(runtime, "SYNC_SOURCE_INDEX_ENABLED", True),
            mock.patch.object(runtime, "SYNC_RAG_ENABLED", True),
            mock.patch.object(mv, "_load_and_validate_store") as load,
            mv.MvPlanRetrievalSession(snap, config_file=self.file) as session,
        ):
            embed = mock.Mock()
            for kind in ("source", "history"):
                for subset in (ui, ui[:1], ui[1:]):
                    hits, stats = mv.retrieve(runtime, snap, subset, kind, config_file=self.file,
                                              session=session, query_embedder=embed)
                    self.assertEqual(hits, [])
                    self.assertEqual(stats["reason"], "menu_or_title")
            embed.assert_not_called()
            load.assert_not_called()
            self.assertIs(session.occurrence_map(), session.occurrence_map())
        self.assertIsNone(session._occurrence_by_id)
        story = item("narrative")
        mixed = ui + [story]
        self.assertEqual(mv._build_mv_query_text(mixed, ev.summarize_target_metadata(mixed, rows), rows),
                         mv._build_mv_query_text([story], ev.summarize_target_metadata([story], rows), rows))

    def test_without_metadata_all_fields_stay_unknown_despite_face_and_popup(self):
        for row in self.snapshot.selected_occurrences:
            unit = self.snapshot.enriched_unit(row)
            mv_ctx = unit.metadata["mv_context_evidence"]
            ne = mv_ctx["narrative_evidence"]
            self.assertEqual(ne["act"], "unknown")
            self.assertEqual(ne["segment"], "unknown")
            self.assertEqual(ne["route"], "unknown")
            self.assertEqual(ne["speaker_id"], "unknown")
            self.assertEqual(ne["speaker_name"], "unknown")
            self.assertEqual(unit.speaker_id, "")
            self.assertEqual(unit.speaker_name, "")
            # Canonical occurrence remains unmutated for strict writeback checks.
            self.assertEqual(row.unit.speaker_id, "")
            self.assertEqual(row.unit.speaker_name, "")

    def test_mixed_menu_event_preserves_narrative_and_isolates_menu_noise(self):
        # Verify per-occurrence classification inside MixedMenuEvent (Map001 event 2)
        roles_by_text = {
            row.unit.source_text: self.snapshot.enriched_unit(row).metadata["mv_context_evidence"]["content_role"]
            for row in self.snapshot.selected_occurrences
            if row.unit.file_rel_path == "data/Map001.json"
        }
        self.assertEqual(roles_by_text["Old Shrine"], "title")
        self.assertEqual(roles_by_text[r"\C[2]【Camp Menu】"], "menu")
        self.assertEqual(roles_by_text[r"\C[1]Save"], "menu")
        self.assertEqual(roles_by_text[r"\C[1]Status"], "menu")
        self.assertEqual(roles_by_text[r"\C[1]Cancel"], "menu")
        # Crucial: narrative dialogue inside 402 choice branch is NOT misclassified or dropped!
        self.assertEqual(roles_by_text["Wait—did you hear footsteps behind the shrine?"], "narrative")

        # Post-processing retrieval simulation on mixed hits
        raw_hits = [
            {"source_id": "m1", "file_rel_path": "data/Map001.json", "source_text": r"\C[2]【Camp Menu】", "content_role": "menu", "score": 0.99},
            {"source_id": "m2", "file_rel_path": "data/Map001.json", "source_text": r"\C[1]Save", "content_role": "menu", "score": 0.98},
            {"source_id": "d1", "file_rel_path": "data/Map001.json", "source_text": r"\C[2]Open Archive", "content_role": "narrative", "score": 0.95},
            {"source_id": "d2", "file_rel_path": "data/Map001.json", "source_text": r"\C[6]\I[12]Open Archive", "content_role": "narrative", "score": 0.94},
            {"source_id": "v1", "file_rel_path": "data/Map001.json", "source_text": r"\C[2]You found \V[1] shards.", "content_role": "narrative", "score": 0.92},
            {"source_id": "v2", "file_rel_path": "data/Map001.json", "source_text": r"\C[6]You found \V[2] shards.", "content_role": "narrative", "score": 0.91},
            {"source_id": "a3", "file_rel_path": "data/Map003.json", "source_text": "He will burn the northern tower tonight.", "content_role": "narrative", "act": "act3", "route": "main", "score": 0.89},
        ]
        target_summary = {
            "target_roles": {"narrative": 1, "menu": 1},
            "has_narrative_targets": True,
            "file_rel_path": "data/Map001.json",
            "block_name": "map:data/Map001.json:event:1:page:0",
            "act": "act1",
            "segment": "prologue",
            "route": "main",
        }
        kept, diag = ev.postprocess_mv_hits(raw_hits, target_summary, act_order=("act1", "act2", "act3"), top_k=5)
        kept_ids = [row["source_id"] for row in kept]
        # Menu noise filtered completely; display-code dup dropped; semantic placeholders preserved; cross-act kept!
        self.assertEqual(kept_ids, ["d1", "v1", "v2", "a3"])
        self.assertEqual(kept[0]["source_text"], r"\C[2]Open Archive")  # original control codes preserved
        self.assertEqual(diag["menu_hits_filtered_count"], 2)
        self.assertEqual(diag["dedup_dropped_count"], 1)
        self.assertEqual(diag["later_act_hit_count"], 1)
        self.assertTrue(diag["cross_act_spoiler_risk"])
        # Budget enforcement
        budgeted, _trunc, total_chars = mv._apply_source_char_budget(kept, char_limit=100, char_budget=60)
        self.assertLessEqual(total_chars, 60)
        self.assertTrue(budgeted)

    def test_metadata_binding_freshness_local_order_and_epistemic_leak_gate(self):
        meta_path = self._write_metadata_file()
        self.config["rpgmaker_mv"]["context_metadata_file"] = str(meta_path)
        self.file.write_text(json.dumps(self.config), encoding="utf-8")
        runtime.load_translator_settings()
        batch.load_batch_settings()
        snap = review_mv_project(self.config, self.file)
        self.assertIsNotNone(snap.context_metadata)
        self.assertIn("context_metadata_digest", material_identity(snap))

        # Verify freshness fails closed when context_metadata_file is modified
        original_text = meta_path.read_text(encoding="utf-8")
        meta_path.write_text(original_text + " ", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "context_metadata_digest"):
            require_material_fresh(
                material_identity(snap),
                live_material_identity(snap, self.config, self.file),
            )
        meta_path.write_text(original_text, encoding="utf-8")

        # Verify same-name speaker disambiguation and local json_path ordering + route boundary stop
        map2_units = [snap.enriched_unit(r) for r in snap.selected_occurrences if r.unit.file_rel_path == "data/Map002.json"]
        jobs = [{"file_rel_path": "data/Map002.json", "tasks": []}]
        translation_plan.attach_context_items_from_units(jobs, {"data/Map002.json": list(reversed(map2_units))})
        ctx_items = jobs[0]["context_items"]
        self.assertEqual(ctx_items[0]["text"], "The guild seal opens the vault.")
        self.assertEqual(ctx_items[1]["text"], "The rebel flare marks the bridge.")
        self.assertEqual(ctx_items[0]["speaker_id"], "ren_automaton")
        window, _diag = translation_plan.build_local_context_window(ctx_items, 0, 1, 5, 5)
        self.assertEqual(window.after, [])  # stopped at route_a / route_b event boundary

        # Verify epistemic leak audit: clean vs leaky Act 1 translation
        act1_row = next(
            r for r in snap.selected_occurrences
            if r.unit.file_rel_path == "data/Map001.json" and "stranger" in r.unit.source_text.lower()
        )
        clean_subj = {"item_id": act1_row.unit.id, "file": "data/Map001.json", "line": 0,
                      "source": act1_row.unit.source_text, "translation": "陌生人，你知道是谁建造了这座神殿吗？"}
        leaky_subj = {"item_id": act1_row.unit.id, "file": "data/Map001.json", "line": 0,
                      "source": act1_row.unit.source_text, "translation": "赛德里克王子，你知道是谁建造了这座神殿吗？"}
        self.assertEqual(ev.audit_mv_epistemic_leakage([clean_subj], snapshot=snap), [])

        warn_findings = ev.audit_mv_epistemic_leakage([leaky_subj], snapshot=snap)
        self.assertEqual(len(warn_findings), 1)
        self.assertEqual(warn_findings[0]["reason_code"], translation_quality.REASON_MV_EPISTEMIC_LEAK)
        self.assertEqual(warn_findings[0]["disposition"], translation_quality.DISPOSITION_WARNING)
        self.assertEqual(translation_quality.summarize_quality_gate(warn_findings)["decision"], "needs_review")

        blocker_policy = {"enabled": True, "rules": {"mv_epistemic_leak": "blocker"}}
        blocker_findings = ev.audit_mv_epistemic_leakage([leaky_subj], snapshot=snap, policy=blocker_policy)
        self.assertEqual(len(blocker_findings), 1)
        self.assertEqual(blocker_findings[0]["disposition"], translation_quality.DISPOSITION_BLOCKER)

        off_policy = {"enabled": True, "rules": {"mv_epistemic_leak": "off"}}
        self.assertEqual(ev.audit_mv_epistemic_leakage([leaky_subj], snapshot=snap, policy=off_policy), [])

    def test_prompt_and_budget_audit_metrics(self):
        # Compare naive unfiltered hits vs isolated/deduped hits under the same budget.
        hits = [
            {"source_id": "n1", "file_rel_path": "data/Map001.json", "source_text": r"\C[2]【Camp Menu】", "content_role": "menu", "score": 0.99},
            {"source_id": "n2", "file_rel_path": "data/Map001.json", "source_text": r"\C[1]Save", "content_role": "menu", "score": 0.98},
            {"source_id": "n3", "file_rel_path": "data/Map001.json", "source_text": r"\C[1]Status", "content_role": "menu", "score": 0.97},
            {"source_id": "g1", "file_rel_path": "data/Map001.json", "source_text": r"\C[2]Open Archive", "content_role": "narrative", "score": 0.95},
            {"source_id": "g2", "file_rel_path": "data/Map001.json", "source_text": r"\C[6]\I[12]Open Archive", "content_role": "narrative", "score": 0.94},
            {"source_id": "g3", "file_rel_path": "data/Map003.json", "source_text": "He will burn the northern tower tonight.", "content_role": "narrative", "act": "act3", "route": "main", "score": 0.90},
        ]
        naive_top = hits[:3]
        naive_valid_share = sum(1 for h in naive_top if h["content_role"] == "narrative") / len(naive_top)
        kept, diag = ev.postprocess_mv_hits(
            hits,
            {"target_roles": {"narrative": 1}, "has_narrative_targets": True,
             "file_rel_path": "data/Map001.json", "act": "act1", "route": "main"},
            act_order=("act1", "act3"),
            top_k=3,
        )
        filtered_valid_share = sum(1 for h in kept if h["content_role"] == "narrative") / len(kept)
        self.assertEqual(naive_valid_share, 0.0)
        self.assertEqual(filtered_valid_share, 1.0)
        self.assertEqual(diag["menu_hits_filtered_count"], 3)
        self.assertEqual(diag["dedup_dropped_count"], 1)
        self.assertEqual(diag["later_act_hit_count"], 1)

    def test_freeze_and_resume_preserves_mv_context_diagnostics(self):
        meta_path = self._write_metadata_file()
        self.config["rpgmaker_mv"]["context_metadata_file"] = str(meta_path)
        self.config["sync"]["rag"] = {
            "enabled": False,
            "embedding_backend": "openai_compatible",
            "embedding_provider": "openai",
            "embedding_model": "original-test-embedding",
            "output_dimensionality": 3,
        }
        self.config["sync"]["source_index"] = {
            "enabled": True,
            "store_dir": str(self.root / "source-index"),
            "min_similarity": 0.1,
            "top_k": 20,
        }
        self.file.write_text(json.dumps(self.config), encoding="utf-8")
        runtime.load_translator_settings()
        batch.load_batch_settings()
        review_mv_project(self.config, self.file)
        with (
            mock.patch.object(runtime, "embed_texts", side_effect=lambda texts, *_args: [[1.0, 0.5, 0.25] for _ in texts]),
            mock.patch.object(runtime, "embed_sync_query_text", return_value=[1.0, 0.5, 0.25]),
            mock.patch.object(runtime, "build_live_embedding_adapter", return_value=mock.Mock(
                receive=mock.Mock(side_effect=lambda request: {
                    "response_payload": {"schema_version": 1, "invalid_usage": False, "rows": [
                        {"index": i, "vector": [1.0, 0.5, 0.25]} for i in range(len(request.inputs))
                    ]},
                    "usage_metadata": {"input_tokens": 10, "total_tokens": 10, "metadata": {}},
                })
            )),
        ):
            status = batch.bootstrap_source_index(skip_prepare=True)
            self.assertTrue(status["prepared"], status)
            snap = runtime.current_mv_sync_snapshot()
            hits, stats = mv.retrieve(
                runtime, snap,
                [{"id": snap.selected_occurrences[0].unit.id, "text": snap.selected_occurrences[0].unit.source_text}],
                "source", execution="sync", config_file=self.file,
                query_embedder=lambda _q: [1.0, 0.5, 0.25],
            )
            self.assertTrue(hits)
            self.assertIn("mv_context_diagnostics", stats)
            self.assertGreater(stats["mv_context_diagnostics"]["menu_hits_filtered_count"], 0)
            self.assertGreater(stats["mv_context_diagnostics"]["dedup_dropped_count"], 0)
            # Every shaped hit retains provenance fields and renders Boundary for later_act.
            shaped, _trunc, _chars = advanced_context.shape_source_hits(hits, 200)
            self.assertTrue(all("mv_scope" in h and "content_role" in h for h in shaped))
            rendered = prompt_context.format_source_hits_block(shaped)
            self.assertIn("Provenance:", rendered)


if __name__ == "__main__":
    unittest.main()
