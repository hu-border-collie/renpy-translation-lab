"""Unit tests for static MV compatibility investigation and draft separation (#756)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from engine_adapters.mv_compatibility import (
    COMPATIBILITY_REPORT_FILENAME,
    COMPATIBILITY_REVIEW_FILENAME,
    SUPPORT_WINDOW_DRAFT_FILENAME,
    STATUS_MATERIAL_CHANGED,
    STATUS_UNKNOWN,
    STATUS_UNSUPPORTED,
    STATUS_VERIFIED,
    export_mv_compatibility_package,
    inspect_mv_compatibility,
)
from engine_adapters.project_config import load_approved_support_window, read_mv_project_config
from engine_adapters.project_setup import build_mv_setup_config
from tests.support.mv_compatibility_fixtures import (
    build_synthetic_mv_project,
    sha256_bytes,
    snapshot_tree,
)


def _finding_codes(report: dict) -> set[str]:
    return {item["code"] for item in report.get("findings") or []}


class MvCompatibilityCoreTests(unittest.TestCase):
    def test_standard_project_layouts_and_verified_vs_unknown(self):
        for layout in ("direct", "www", "original_work"):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / f"game-{layout}"
                built = build_synthetic_mv_project(root, layout=layout, write_approved_window=True)
                before_tree = snapshot_tree(root)

                # Without approved window: never defaults to verified.
                unknown_report = inspect_mv_compatibility(built["input_root"])
                self.assertEqual(unknown_report["compatibility_status"], STATUS_UNKNOWN)
                self.assertEqual(Path(unknown_report["content_root"]), built["content_root"])
                self.assertFalse(unknown_report["game_scripts_executed"])
                self.assertFalse(unknown_report["provider_requests_made"])
                self.assertFalse(unknown_report["may_be_used_as_support_window"])
                self.assertEqual(unknown_report["draft"]["approval_status"], "pending_review")
                self.assertFalse(unknown_report["draft"]["approved"])
                self.assertFalse(unknown_report["draft"]["may_be_used_as_support_window"])
                self.assertTrue(unknown_report["draft"]["candidate_ready_for_review"])
                self.assertIsNotNone(unknown_report["draft"]["candidate_support_window"])

                # With matching approved window: verified.
                verified_report = inspect_mv_compatibility(
                    built["input_root"],
                    approved_window_file=built["approved_window_path"],
                )
                self.assertEqual(verified_report["compatibility_status"], STATUS_VERIFIED)
                self.assertEqual(verified_report["core_summary"]["present_count"], 6)
                self.assertEqual(verified_report["core_summary"]["resolved_version"], "1.6.1")
                self.assertFalse(verified_report["core_summary"]["version_conflict"])
                self.assertFalse(verified_report["approved_window_diff"]["has_changes"])
                self.assertEqual(snapshot_tree(root), before_tree)

    def test_static_inspection_never_spawns_subprocess_or_exec(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "game"
            built = build_synthetic_mv_project(root, include_never_execute_guard=True)
            with mock.patch("subprocess.run", side_effect=AssertionError("must not run")), \
                    mock.patch("subprocess.Popen", side_effect=AssertionError("must not run")):
                report = inspect_mv_compatibility(built["input_root"])
            self.assertEqual(report["compatibility_status"], STATUS_UNKNOWN)
            self.assertFalse(report["game_scripts_executed"])

    def test_unknown_and_disabled_plugins_and_unregistered_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "game"
            plugins = [
                {"name": "GALV_MessageStyles", "status": False, "parameters": {"Font": "A"}},
                {"name": "CustomHelper", "status": True, "parameters": {"nested": {"k": "v"}}},
                {"name": "InactiveExtension", "status": False, "parameters": {}},
            ]
            built = build_synthetic_mv_project(
                root,
                plugins=plugins,
                plugin_files={
                    "js/plugins/CustomHelper.js": b"/*: @plugindesc Custom @author Me */\n// Window_Message\n",
                    "js/plugins/UnregisteredNote.js": b"// Not in $plugins.\n",
                },
                write_approved_window=True,
            )
            report = inspect_mv_compatibility(
                built["input_root"], approved_window_file=built["approved_window_path"]
            )
            self.assertEqual(report["compatibility_status"], STATUS_VERIFIED)
            self.assertEqual(report["plugins_registry"]["valid_entry_count"], 3)
            self.assertEqual(report["plugins_registry"]["enabled_count"], 1)
            self.assertEqual(report["plugins_registry"]["disabled_count"], 2)
            by_name = {row["name"]: row for row in report["plugins"]}
            self.assertEqual(by_name["CustomHelper"]["impact_scope"], "unknown")
            self.assertEqual(by_name["CustomHelper"]["string_parameter_leaf_count"], 1)
            self.assertIn("message_window", by_name["CustomHelper"]["static_clues"])
            self.assertEqual(by_name["InactiveExtension"]["impact_scope"], "unknown")
            self.assertFalse(by_name["InactiveExtension"]["enabled"])
            self.assertEqual(
                by_name["GALV_MessageStyles"]["impact_scope"],
                "disabled_in_registry_requires_verification",
            )
            self.assertFalse(report["draft"]["candidate_support_window"]["message_styles"])
            self.assertEqual(
                [row["file_rel_path"] for row in report["unregistered_plugin_files"]],
                ["js/plugins/UnregisteredNote.js"],
            )
            self.assertNotIn(
                "js/plugins/UnregisteredNote.js",
                report["draft"]["candidate_support_window"]["material_sha256"],
            )
            self.assertIn("plugin.unknown_impact_scope", _finding_codes(report))

    def test_renamed_changed_added_removed_plugin_and_profile_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "game"
            window_path = Path(tmp) / "approved-window.json"
            original_plugin = b"/*: @version 1.0 @target MV */\n// Unique inert marker alpha.\n"
            other_plugin = b"/*: @version 1.0 @target MV */\n// Original beta.\n"
            build_synthetic_mv_project(
                root,
                plugins=[
                    {"name": "GALV_MessageStyles", "status": True, "parameters": {}},
                    {"name": "AlphaPlugin", "status": True, "parameters": {}},
                    {"name": "BetaPlugin", "status": True, "parameters": {}},
                ],
                plugin_files={
                    "js/plugins/AlphaPlugin.js": original_plugin,
                    "js/plugins/BetaPlugin.js": other_plugin,
                },
                write_approved_window=True,
                approved_window_path=window_path,
            )
            window_bytes_before = window_path.read_bytes()

            # Mutate the game directory: rename Alpha -> AlphaRenamed (same SHA-256),
            # modify Beta bytes, disable GALV_MessageStyles, add GammaPlugin.
            (root / "js/plugins/AlphaPlugin.js").unlink()
            (root / "js/plugins/AlphaRenamed.js").write_bytes(original_plugin)
            (root / "js/plugins/BetaPlugin.js").write_bytes(other_plugin + b"// Changed.\n")
            (root / "js/plugins/GammaPlugin.js").write_bytes(b"/*: @version 0.9 @target MV */\n")
            new_registry = [
                {"name": "GALV_MessageStyles", "status": False, "parameters": {}},
                {"name": "AlphaRenamed", "status": True, "parameters": {}},
                {"name": "BetaPlugin", "status": True, "parameters": {}},
                {"name": "GammaPlugin", "status": True, "parameters": {}},
            ]
            (root / "js/plugins.js").write_text(
                "var $plugins = " + json.dumps(new_registry) + ";\n", encoding="utf-8"
            )

            report = inspect_mv_compatibility(root, approved_window_file=window_path)
            self.assertEqual(report["compatibility_status"], STATUS_MATERIAL_CHANGED)
            diff = report["approved_window_diff"]
            self.assertTrue(diff["has_changes"])
            self.assertTrue(diff["message_styles_changed"])
            self.assertEqual(len(diff["renamed_plugins"]), 1)
            self.assertEqual(diff["renamed_plugins"][0]["old_path"], "js/plugins/AlphaPlugin.js")
            self.assertEqual(diff["renamed_plugins"][0]["new_path"], "js/plugins/AlphaRenamed.js")
            self.assertEqual(diff["renamed_plugins"][0]["sha256"], sha256_bytes(original_plugin))
            changed_paths = {row["file_rel_path"] for row in diff["changed_materials"]}
            self.assertIn("js/plugins/BetaPlugin.js", changed_paths)
            self.assertIn("js/plugins.js", changed_paths)
            added_paths = {row["file_rel_path"] for row in diff["added_materials"]}
            self.assertIn("js/plugins/GammaPlugin.js", added_paths)
            codes = _finding_codes(report)
            self.assertIn("plugin.renamed_from_approved", codes)
            self.assertIn("material.sha256_changed", codes)
            self.assertIn("plugin.added_since_approved", codes)
            self.assertIn("plugin.message_styles_profile_changed", codes)
            # Existing approved window must remain untouched.
            self.assertEqual(window_path.read_bytes(), window_bytes_before)

    def test_missing_core_disabled_plugin_registry_and_data_baseline(self):
        cases = [
            ("missing_core", "core.file_missing"),
            ("missing_disabled_plugin", "plugin.file_missing"),
            ("missing_registry", "plugins_registry.missing"),
            ("missing_common_events", "data.baseline_missing"),
        ]
        for case, expected_code in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / case
                plugins = (
                    [{"name": "DisabledMissing", "status": False, "parameters": {}}]
                    if case == "missing_disabled_plugin"
                    else None
                )
                build_synthetic_mv_project(
                    root,
                    plugins=plugins,
                    include_data_baseline=(case != "missing_common_events"),
                )
                if case == "missing_core":
                    (root / "js/rpg_windows.js").unlink()
                elif case == "missing_disabled_plugin":
                    (root / "js/plugins/DisabledMissing.js").unlink()
                elif case == "missing_registry":
                    (root / "js/plugins.js").unlink()
                report = inspect_mv_compatibility(root)
                self.assertEqual(report["compatibility_status"], STATUS_UNSUPPORTED)
                self.assertIn(expected_code, _finding_codes(report))
                self.assertFalse(report["draft"]["candidate_ready_for_review"])
                self.assertIsNone(report["draft"]["candidate_support_window"])

    def test_unparseable_and_malformed_plugins_js(self):
        bad_payloads = [
            ("missing_assign", b"// no plugins array here\n", "plugins_registry.parse_error"),
            ("invalid_json", b"var $plugins = [{broken}];\n", "plugins_registry.parse_error"),
            (
                "duplicate_name",
                b'var $plugins = [{"name":"Dup","status":true},{"name":"Dup","status":false}];\n',
                "plugin.duplicate_registration",
            ),
            (
                "non_bool_status",
                b'var $plugins = [{"name":"BadStatus","status":"true"}];\n',
                "plugin.invalid_status",
            ),
            (
                "traversal_name",
                b'var $plugins = [{"name":"../escape","status":true}];\n',
                "plugin.invalid_name",
            ),
        ]
        for name, raw_js, expected_code in bad_payloads:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / name
                build_synthetic_mv_project(root, plugins_js_bytes=raw_js)
                report = inspect_mv_compatibility(root)
                self.assertEqual(report["compatibility_status"], STATUS_UNSUPPORTED)
                self.assertFalse(report["plugins_registry"]["parse_ok"])
                self.assertIn(expected_code, _finding_codes(report))
                self.assertIsNone(report["draft"]["candidate_support_window"])

    def test_version_conflicts_are_preserved_as_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "conflict"
            built = build_synthetic_mv_project(
                root,
                core_header_version="1.6.2",
                core_runtime_version="1.6.1",
                plugins=[{"name": "ConflictPlugin", "status": True, "parameters": {}}],
                plugin_files={
                    "js/plugins/ConflictPlugin.js": (
                        b"// ConflictPlugin version 1.2\n"
                        b"/*: @version 1.5 @target MV */\n"
                    )
                },
                write_approved_window=True,
            )
            report = inspect_mv_compatibility(
                built["input_root"], approved_window_file=built["approved_window_path"]
            )
            self.assertTrue(report["core_summary"]["version_conflict"])
            self.assertEqual(report["core_summary"]["resolved_version"], "unknown")
            self.assertEqual(report["core_summary"]["distinct_versions"], ["1.6.1", "1.6.2"])
            self.assertIn("core.version_declaration_conflict", _finding_codes(report))
            plugin = report["plugins"][0]
            self.assertTrue(plugin["version_conflict"])
            self.assertEqual(plugin["resolved_version"], "unknown")
            self.assertIn("plugin.version_declaration_conflict", _finding_codes(report))
            # Even when approved window hashes match, conflict warning remains visible.
            self.assertEqual(report["compatibility_status"], STATUS_VERIFIED)
            self.assertEqual(report["core_summary"]["upstream_byte_equivalence"], "unknown")

    def test_mz_mixing_detection_vs_plugin_filename_negative_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Mixed MV + rmmz_core.js -> unsupported
            mixed = Path(tmp) / "mixed"
            build_synthetic_mv_project(
                mixed,
                extra_files={"js/rmmz_core.js": b"// Synthetic MZ core marker.\n"},
            )
            mixed_report = inspect_mv_compatibility(mixed)
            self.assertEqual(mixed_report["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertTrue(mixed_report["engine_assessment"]["mv_mz_mixed"])
            self.assertIn("engine.mv_mz_mixed", _finding_codes(mixed_report))

            # 2. Plugin declaring @target MZ only -> unsupported
            mz_target = Path(tmp) / "mz-target"
            build_synthetic_mv_project(
                mz_target,
                plugins=[{"name": "OnlyMzPlugin", "status": True, "parameters": {}}],
                plugin_files={
                    "js/plugins/OnlyMzPlugin.js": b"/*: @target MZ @version 1.0 */\n",
                },
            )
            mz_target_report = inspect_mv_compatibility(mz_target)
            self.assertEqual(mz_target_report["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertTrue(mz_target_report["engine_assessment"]["mv_mz_mixed"])
            self.assertIn("plugin.mz_target_unsupported", _finding_codes(mz_target_report))

            # 3. Negative control: plugin filename contains "MZ" but @target MV -> NOT MZ engine
            neg = Path(tmp) / "neg-control"
            build_synthetic_mv_project(
                neg,
                plugins=[{"name": "MOG_PictureEffectsMZ", "status": True, "parameters": {}}],
                plugin_files={
                    "js/plugins/MOG_PictureEffectsMZ.js": b"/*: @target MV @version 1.0 */\n",
                },
            )
            neg_report = inspect_mv_compatibility(neg)
            self.assertEqual(neg_report["compatibility_status"], STATUS_UNKNOWN)
            self.assertFalse(neg_report["engine_assessment"]["mv_mz_mixed"])
            self.assertNotIn("engine.mv_mz_mixed", _finding_codes(neg_report))
            self.assertNotIn("plugin.mz_target_unsupported", _finding_codes(neg_report))

    def test_export_safety_and_draft_report_rejected_as_approved_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "game"
            target = Path(tmp) / "target"
            export_dir = Path(tmp) / "review-out"
            built = build_synthetic_mv_project(root, write_approved_window=True)
            build_synthetic_mv_project(target)
            before_source = snapshot_tree(root)
            before_window = built["approved_window_path"].read_bytes()

            report = inspect_mv_compatibility(root, approved_window_file=built["approved_window_path"])
            # Refuse exporting inside game root.
            with self.assertRaisesRegex(ValueError, "independent"):
                export_mv_compatibility_package(report, root / "inside-export")

            # Export cleanly to independent dir.
            artifacts = export_mv_compatibility_package(
                report,
                export_dir,
                protected_paths=[target, built["approved_window_path"]],
            )
            report_path = Path(artifacts["report_path"])
            draft_path = Path(artifacts["draft_path"])
            review_path = Path(artifacts["review_markdown_path"])
            self.assertEqual(report_path.name, COMPATIBILITY_REPORT_FILENAME)
            self.assertEqual(draft_path.name, SUPPORT_WINDOW_DRAFT_FILENAME)
            self.assertEqual(review_path.name, COMPATIBILITY_REVIEW_FILENAME)
            self.assertTrue(report_path.is_file())
            self.assertTrue(draft_path.is_file())
            self.assertTrue(review_path.is_file())

            # Refuse overwriting existing export files.
            saved_draft = draft_path.read_bytes()
            with self.assertRaisesRegex(ValueError, "overwrite"):
                export_mv_compatibility_package(report, export_dir)
            self.assertEqual(draft_path.read_bytes(), saved_draft)

            # Neither draft nor report can be loaded as an approved support window.
            cfg_file = Path(tmp) / "translator_config.json"
            for bad_window in (draft_path, report_path):
                with self.subTest(bad_window=bad_window.name):
                    with self.assertRaisesRegex(ValueError, "cannot be used directly"):
                        load_approved_support_window(bad_window)
                    cfg = {
                        "engine": "rpgmaker_mv",
                        "game_root": str(target),
                        "rpgmaker_mv": {
                            "source_root": str(root),
                            "support_window_file": str(bad_window),
                        },
                    }
                    with self.assertRaisesRegex(ValueError, "cannot be used directly"):
                        read_mv_project_config(cfg, cfg_file)
                    with self.assertRaisesRegex(ValueError, "cannot be used directly"):
                        build_mv_setup_config(
                            cfg,
                            cfg_file,
                            target_root=str(target),
                            source_root=str(root),
                            support_window_file=str(bad_window),
                        )
                    check = inspect_mv_compatibility(root, approved_window_file=bad_window)
                    self.assertEqual(check["compatibility_status"], STATUS_UNSUPPORTED)
                    self.assertEqual(check["approved_window"]["status"], "draft_rejected")

            # Source tree and existing approved window are completely unchanged.
            self.assertEqual(snapshot_tree(root), before_source)
            self.assertEqual(built["approved_window_path"].read_bytes(), before_window)

    def test_six_core_header_162_runtime_161_divergence_not_mz_or_approved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "core-162-161"
            built = build_synthetic_mv_project(
                root,
                core_header_version="1.6.2",
                core_runtime_version="1.6.1",
                write_approved_window=False,
            )
            before_tree = snapshot_tree(root)
            with mock.patch("subprocess.run", side_effect=AssertionError("must not run")), \
                    mock.patch("subprocess.Popen", side_effect=AssertionError("must not run")):
                report = inspect_mv_compatibility(built["input_root"])

            self.assertEqual(report["compatibility_status"], STATUS_UNKNOWN)
            self.assertFalse(report["engine_assessment"]["mv_mz_mixed"])
            self.assertFalse(report["engine_assessment"]["mz_only"])
            summary = report["core_summary"]
            self.assertEqual(summary["present_count"], 6)
            self.assertTrue(summary["version_conflict"])
            self.assertEqual(summary["distinct_versions"], ["1.6.1", "1.6.2"])
            self.assertEqual(summary["resolved_version"], "unknown")
            self.assertEqual(summary["upstream_byte_equivalence"], "unknown")

            decls = summary["version_declarations"]
            header_decls = [d for d in decls if d["source"] == "header_comment" and d["value"] == "1.6.2"]
            runtime_decls = [
                d for d in decls
                if d["source"] == "runtime_constant:Utils.RPGMAKER_VERSION" and d["value"] == "1.6.1"
            ]
            self.assertEqual(len(header_decls), 6)
            self.assertEqual(len(runtime_decls), 1)
            self.assertEqual(runtime_decls[0]["file_rel_path"], "js/rpg_core.js")
            self.assertIsInstance(runtime_decls[0]["line"], int)
            for decl in header_decls:
                self.assertIsInstance(decl["line"], int)

            conflict_findings = [
                item for item in report["findings"]
                if item["code"] == "core.version_declaration_conflict"
            ]
            self.assertEqual(len(conflict_findings), 1)
            self.assertIn("不等同于 MV/MZ 混用", conflict_findings[0]["message"])
            self.assertIn("不证明为官方原版或已批准版本", conflict_findings[0]["message"])

            draft = report["draft"]
            self.assertFalse(draft["approved"])
            self.assertFalse(draft["may_be_used_as_support_window"])
            self.assertTrue(
                any(item["code"] == "core.version_declaration_conflict" for item in draft["review_required_items"])
            )
            self.assertFalse(report["game_scripts_executed"])
            self.assertFalse(report["provider_requests_made"])
            self.assertEqual(snapshot_tree(root), before_tree)

    def test_plugin_order_swap_disabled_row_change_duplicate_and_case_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "plugins-order"
            window_path = Path(tmp) / "approved-window.json"
            base_export = Path(tmp) / "base-export"
            plugin_a_bytes = b"/*: @version 1.0 @target MV */\n// PluginA inert marker.\n"
            plugin_b_bytes = b"/*: @version 1.0 @target MV */\n// PluginB inert marker.\n"
            disabled_c_bytes = b"/*: @version 1.0 @target MV */\n// DisabledC inert marker.\n"
            base_plugins = [
                {"name": "PluginA", "status": True, "description": "A", "parameters": {"k": "1"}},
                {"name": "PluginB", "status": True, "description": "B", "parameters": {"k": "2"}},
                {"name": "DisabledC", "status": False, "description": "C", "parameters": {"opt": "off"}},
            ]
            build_synthetic_mv_project(
                root,
                plugins=base_plugins,
                plugin_files={
                    "js/plugins/PluginA.js": plugin_a_bytes,
                    "js/plugins/PluginB.js": plugin_b_bytes,
                    "js/plugins/DisabledC.js": disabled_c_bytes,
                },
                write_approved_window=True,
                approved_window_path=window_path,
            )
            base_report = inspect_mv_compatibility(root, approved_window_file=window_path)
            self.assertEqual(base_report["compatibility_status"], STATUS_VERIFIED)
            base_artifacts = export_mv_compatibility_package(base_report, base_export)
            prev_report_path = Path(base_artifacts["report_path"])

            # 1. Swap enabled plugin order AND edit disabled row without changing .js bytes.
            swapped_plugins = [
                {"name": "PluginB", "status": True, "description": "B", "parameters": {"k": "2"}},
                {"name": "PluginA", "status": True, "description": "A", "parameters": {"k": "1"}},
                {"name": "DisabledC", "status": False, "description": "C edited", "parameters": {"opt": "changed"}},
            ]
            (root / "js/plugins.js").write_text(
                "var $plugins = " + json.dumps(swapped_plugins) + ";\n", encoding="utf-8"
            )
            window_only_report = inspect_mv_compatibility(root, approved_window_file=window_path)
            self.assertEqual(window_only_report["compatibility_status"], STATUS_MATERIAL_CHANGED)
            self.assertTrue(window_only_report["approved_window_diff"]["plugins_registry_changed"])
            self.assertEqual(window_only_report["plugins_registry"]["enabled_order"], ["PluginB", "PluginA"])
            self.assertIn("plugins_registry.order_or_entry_changed", _finding_codes(window_only_report))

            diff_report = inspect_mv_compatibility(
                root,
                approved_window_file=window_path,
                previous_report_file=prev_report_path,
            )
            self.assertEqual(diff_report["compatibility_status"], STATUS_MATERIAL_CHANGED)
            pdiff = diff_report["previous_report_diff"]
            self.assertTrue(pdiff["enabled_order_changed"])
            self.assertEqual(pdiff["previous_enabled_order"], ["PluginA", "PluginB"])
            self.assertEqual(pdiff["current_enabled_order"], ["PluginB", "PluginA"])
            self.assertFalse(pdiff["runtime_execution_assumed"])
            disabled_changes = {row["name"]: row for row in pdiff["disabled_entry_changes"]}
            self.assertIn("DisabledC", disabled_changes)
            self.assertIn("entry_changed", disabled_changes["DisabledC"]["change_types"])
            self.assertFalse(disabled_changes["DisabledC"]["runtime_execution_assumed"])
            codes = _finding_codes(diff_report)
            self.assertIn("plugin.enabled_order_changed", codes)
            self.assertIn("plugin.disabled_entry_changed", codes)
            by_name = {row["name"]: row for row in diff_report["plugins"]}
            self.assertFalse(by_name["DisabledC"]["runtime_execution_assumed"])
            self.assertEqual(
                by_name["DisabledC"]["execution_note"],
                "disabled_in_plugins_js_not_executed_static_inspection_only",
            )
            md_export = export_mv_compatibility_package(diff_report, Path(tmp) / "diff-export")
            md_text = Path(md_export["review_markdown_path"]).read_text(encoding="utf-8")
            self.assertIn("禁用（未执行）", md_text)
            self.assertIn("启用插件顺序变化：是", md_text)
            self.assertIn("DisabledC", md_text)

            # 2. Exact duplicate (enabled + disabled) -> unsupported.
            dup_root = Path(tmp) / "dup"
            build_synthetic_mv_project(
                dup_root,
                plugins=[
                    {"name": "DupPlugin", "status": True, "parameters": {}},
                    {"name": "DupPlugin", "status": False, "parameters": {}},
                ],
            )
            dup_before = snapshot_tree(dup_root)
            dup_report = inspect_mv_compatibility(dup_root)
            self.assertEqual(dup_report["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertIn("plugin.duplicate_registration", _finding_codes(dup_report))
            self.assertEqual(dup_report["plugins_registry"]["duplicate_names"], ["DupPlugin"])
            self.assertIsNone(dup_report["draft"]["candidate_support_window"])
            self.assertEqual(snapshot_tree(dup_root), dup_before)

            # 3. Case-sensitivity collision (enabled + disabled) -> unsupported.
            case_root = Path(tmp) / "case-collision"
            build_synthetic_mv_project(
                case_root,
                plugins=[
                    {"name": "AlphaTool", "status": True, "parameters": {}},
                    {"name": "alphatool", "status": False, "parameters": {}},
                ],
                plugin_files={
                    "js/plugins/AlphaTool.js": b"/*: @version 1.0 @target MV */\n",
                    "js/plugins/alphatool.js": b"/*: @version 1.0 @target MV */\n",
                },
            )
            case_before = snapshot_tree(case_root)
            case_report = inspect_mv_compatibility(case_root)
            self.assertEqual(case_report["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertFalse(case_report["plugins_registry"]["parse_ok"])
            self.assertIn("plugin.case_collision", _finding_codes(case_report))
            collisions = case_report["plugins_registry"]["case_collisions"]
            self.assertEqual(len(collisions), 1)
            self.assertEqual(collisions[0]["canonical"], "alphatool")
            self.assertEqual(collisions[0]["names"], ["AlphaTool", "alphatool"])
            self.assertEqual(collisions[0]["enabled_states"], [True, False])
            self.assertIsNone(case_report["draft"]["candidate_support_window"])
            self.assertEqual(snapshot_tree(case_root), case_before)

    def test_static_js_parsing_rejects_commented_or_bypassed_declarations(self):
        # P1-3: commented $plugins, leading code before $plugins, commented RPGMAKER_NAME,
        # mz_header_comment, non-rpg_core engine declaration, and 3 @target MZ bypasses.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            # 1. Commented-out $plugins
            c_plugins = base / "commented-plugins"
            build_synthetic_mv_project(
                c_plugins,
                plugins_js_bytes=b'// var $plugins = [{"name":"Ghost","status":true}];\n',
            )
            r = inspect_mv_compatibility(c_plugins)
            self.assertEqual(r["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertFalse(r["plugins_registry"]["parse_ok"])
            self.assertIn("plugins_registry.parse_error", _finding_codes(r))

            # 2. Leading executable statement before var $plugins
            lead_code = base / "leading-code"
            build_synthetic_mv_project(
                lead_code,
                plugins_js_bytes=(
                    b'PluginManager.loadScript("HiddenEvil");\n'
                    b'var $plugins = [{"name":"GALV_MessageStyles","status":true,"parameters":{}}];\n'
                ),
            )
            r = inspect_mv_compatibility(lead_code)
            self.assertEqual(r["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertIn("plugins_registry.parse_error", _finding_codes(r))

            # 3. Commented-out Utils.RPGMAKER_NAME
            c_core = base / "commented-core"
            build_synthetic_mv_project(c_core)
            core_path = c_core / "js/rpg_core.js"
            core_path.write_text(
                "// rpg_core.js v1.6.1\n// Utils.RPGMAKER_NAME = 'MV';\nUtils.RPGMAKER_VERSION = '1.6.1';\n",
                encoding="utf-8",
            )
            r = inspect_mv_compatibility(c_core)
            self.assertEqual(r["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertIn("core.engine_declaration_missing", _finding_codes(r))

            # 4. mz_header_comment in rpg_core.js
            mz_hdr = base / "mz-header"
            build_synthetic_mv_project(mz_hdr)
            (mz_hdr / "js/rpg_core.js").write_text(
                "// rmmz_core.js v1.8.0\nUtils.RPGMAKER_NAME = 'MV';\nUtils.RPGMAKER_VERSION = '1.6.1';\n",
                encoding="utf-8",
            )
            r = inspect_mv_compatibility(mz_hdr)
            self.assertEqual(r["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertTrue(r["engine_assessment"]["mv_mz_mixed"])
            self.assertIn("engine.mv_mz_mixed", _finding_codes(r))

            # 5. Non-rpg_core.js declaring MZ
            mgr_mz = base / "mgr-mz"
            build_synthetic_mv_project(mgr_mz)
            (mgr_mz / "js/rpg_managers.js").write_text(
                "// rpg_managers.js v1.6.1\nUtils.RPGMAKER_NAME = 'MZ';\n",
                encoding="utf-8",
            )
            r = inspect_mv_compatibility(mgr_mz)
            self.assertEqual(r["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertTrue(r["engine_assessment"]["mv_mz_mixed"])
            self.assertIn("engine.mv_mz_mixed", _finding_codes(r))

            # 6. Three @target MZ bypass shapes + negative control (@target MV MZ)
            bypass_cases = {
                "same_line_mv": b"/*: @target MZ @plugindesc Ported from MV */\n",
                "semicolon": b"/*:\n * @target MZ;\n * @version 1.0\n */\n",
                "line_205": (
                    b"/*:\n" + b" * param filler\n" * 204 + b" * @target MZ\n */\n"
                ),
            }
            for case_name, content in bypass_cases.items():
                with self.subTest(bypass=case_name):
                    d = base / f"mz-target-{case_name}"
                    build_synthetic_mv_project(
                        d,
                        plugins=[{"name": "SneakyPlugin", "status": True, "parameters": {}}],
                        plugin_files={"js/plugins/SneakyPlugin.js": content},
                    )
                    r = inspect_mv_compatibility(d)
                    self.assertEqual(r["compatibility_status"], STATUS_UNSUPPORTED)
                    self.assertTrue(r["engine_assessment"]["mv_mz_mixed"])
                    self.assertIn("plugin.mz_target_unsupported", _finding_codes(r))

            dual = base / "dual-target"
            build_synthetic_mv_project(
                dual,
                plugins=[{"name": "DualPlugin", "status": True, "parameters": {}}],
                plugin_files={"js/plugins/DualPlugin.js": b"/*: @target MV MZ @version 1.0 */\n"},
            )
            r = inspect_mv_compatibility(dual)
            self.assertEqual(r["compatibility_status"], STATUS_UNKNOWN)
            self.assertFalse(r["engine_assessment"]["mv_mz_mixed"])
            self.assertNotIn("plugin.mz_target_unsupported", _finding_codes(r))

    def test_data_baseline_and_plugins_dir_containment_and_no_rglob(self):
        # P1-4 & P3-3: non-regular Map001.json dir, nested Map999.json ignored,
        # symlinked Map001.json and escaping js/plugins symlink refused cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            outside = base / "outside"
            outside.mkdir()
            (outside / "PrivateLeak.js").write_bytes(b"// external secret marker\n")
            (outside / "Map001.json").write_text('{"events":[null]}\n', encoding="utf-8")

            # Directory named Map001.json must NOT count as valid map baseline.
            dir_map = base / "dir-map"
            build_synthetic_mv_project(dir_map)
            (dir_map / "data/Map001.json").unlink()
            (dir_map / "data/Map001.json").mkdir()
            r = inspect_mv_compatibility(dir_map)
            self.assertEqual(r["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertEqual(r["data_baseline"]["map_count"], 0)
            self.assertIn("data.path_invalid", _finding_codes(r))

            # Nested data/sub/Map999.json must NOT be traversed or counted.
            nested = base / "nested-map"
            build_synthetic_mv_project(nested)
            (nested / "data/Map001.json").unlink()
            (nested / "data/sub").mkdir()
            (nested / "data/sub/Map999.json").write_text('{"events":[null]}\n', encoding="utf-8")
            r = inspect_mv_compatibility(nested)
            self.assertEqual(r["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertEqual(r["data_baseline"]["map_count"], 0)
            self.assertIn("data.baseline_missing", _finding_codes(r))

            # Symlink test (uses mock so it runs deterministically even without Windows symlink privilege).
            sym_root = base / "sym-plugins"
            build_synthetic_mv_project(sym_root)
            orig_is_symlink = Path.is_symlink

            def fake_symlink(self_path: Path) -> bool:
                if (self_path.name == "plugins" and self_path.parent.name == "js") or (
                    self_path.name == "Map001.json" and self_path.parent.name == "data"
                ):
                    return True
                return orig_is_symlink(self_path)

            with mock.patch.object(Path, "is_symlink", fake_symlink):
                r = inspect_mv_compatibility(sym_root)
            self.assertEqual(r["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertIn("plugins_dir.path_invalid", _finding_codes(r))
            self.assertIn("data.path_invalid", _finding_codes(r))
            self.assertEqual(r["data_baseline"]["map_count"], 0)
            self.assertEqual(r["unregistered_plugin_files"], [])

    def test_malformed_previous_report_and_deeply_nested_parameters_do_not_crash(self):
        # P2-1 & P2-2
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            game = base / "game"
            build_synthetic_mv_project(game)

            for idx, payload in enumerate((
                {"kind": "mv_compatibility_report", "plugins_registry": [], "plugins": []},
                {"kind": "mv_compatibility_report", "plugins_registry": {}, "plugins": "bad"},
                {"kind": "mv_compatibility_report", "plugins_registry": {}, "plugins": [123]},
                {"kind": "mv_compatibility_report", "plugins_registry": {"enabled_order": [1]}, "plugins": []},
            )):
                bad_prev = base / f"bad_prev_{idx}.json"
                bad_prev.write_text(json.dumps(payload), encoding="utf-8")
                r = inspect_mv_compatibility(game, previous_report_file=bad_prev)
                self.assertEqual(r["compatibility_status"], STATUS_UNSUPPORTED)
                self.assertEqual(r["previous_report"]["status"], "invalid")
                self.assertIn("previous_report.invalid", _finding_codes(r))

            # Deeply nested parameters (depth 1200) must not raise RecursionError:
            # either counted iteratively or rejected cleanly as plugins_registry.parse_error.
            deep_game = base / "deep-game"
            deep_json = (
                'var $plugins = [{"name":"DeepPlugin","status":true,"parameters":'
                + '{"a":' * 1200 + '"leaf"' + '}' * 1200
                + '}];\n'
            ).encode("utf-8")
            build_synthetic_mv_project(
                deep_game,
                plugins=[{"name": "DeepPlugin", "status": True, "parameters": {}}],
                plugins_js_bytes=deep_json,
            )
            r = inspect_mv_compatibility(deep_game)
            if r["plugins_registry"]["parse_ok"]:
                self.assertEqual(r["compatibility_status"], STATUS_UNKNOWN)
                self.assertEqual(r["plugins"][0]["string_parameter_leaf_count"], 1)
            else:
                self.assertEqual(r["compatibility_status"], STATUS_UNSUPPORTED)
                self.assertIn("plugins_registry.parse_error", _finding_codes(r))

            # Explicit RecursionError from JSON parser is also caught cleanly as unsupported.
            with mock.patch("engine_adapters.mv_compatibility.json.loads", side_effect=RecursionError("deep")):
                r_rec = inspect_mv_compatibility(deep_game)
            self.assertEqual(r_rec["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertIn("plugins_registry.parse_error", _finding_codes(r_rec))

    def test_plugin_help_and_engine_mentions_do_not_cause_false_version_conflict(self):
        # P3-1
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "p3-1"
            build_synthetic_mv_project(
                root,
                plugins=[{"name": "CleanHelpPlugin", "status": True, "parameters": {}}],
                plugin_files={
                    "js/plugins/CleanHelpPlugin.js": (
                        b"/*:\n"
                        b" * @plugindesc Synthetic plugin\n"
                        b" * @version 1.2\n"
                        b" * @target MV\n"
                        b" * @help\n"
                        b" * Requires RPG Maker MV v1.6.1\n"
                        b" * v1.0 - initial release\n"
                        b" */\n"
                    )
                },
            )
            r = inspect_mv_compatibility(root)
            plugin = r["plugins"][0]
            self.assertFalse(plugin["version_conflict"])
            self.assertEqual(plugin["resolved_version"], "1.2")
            self.assertEqual(plugin["distinct_versions"], ["1.2"])
            self.assertNotIn("plugin.version_declaration_conflict", _finding_codes(r))

    def test_plugin_disk_filename_case_mismatch_reported_without_duplicate_unregistered(self):
        # P3-2: force actual lowercase filename on disk on both Windows and POSIX.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "p3-2"
            build_synthetic_mv_project(
                root,
                plugins=[{"name": "Alpha", "status": True, "parameters": {}}],
            )
            exact = root / "js/plugins/Alpha.js"
            if exact.exists():
                exact.unlink()
            (root / "js/plugins/alpha.js").write_bytes(b"/*: @version 1.0 @target MV */\n")
            r = inspect_mv_compatibility(root)
            self.assertEqual(r["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertIn("plugin.filename_case_mismatch", _finding_codes(r))
            self.assertTrue(r["plugins"][0]["disk_filename_case_mismatch"])
            self.assertEqual(r["plugins"][0]["actual_disk_filename"], "alpha.js")
            self.assertEqual(r["unregistered_plugin_files"], [])

    def test_outer_package_and_original_work_roots_protected_on_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            # www layout: outer pkg/ with package.json must be protected even when content_root is pkg/www.
            pkg = base / "pkg"
            built_pkg = build_synthetic_mv_project(pkg, layout="www", write_approved_window=True)
            (pkg / "package.json").write_text('{"name":"pkg-demo"}\n', encoding="utf-8")
            src_pkg = base / "src_pkg"
            build_synthetic_mv_project(src_pkg, layout="www")
            cfg_pkg = base / "cfg_pkg.json"
            cfg_pkg.write_text(
                json.dumps({
                    "engine": "rpgmaker_mv",
                    "game_root": "pkg",
                    "rpgmaker_mv": {
                        "source_root": "src_pkg",
                        "support_window_file": str(built_pkg["approved_window_path"]),
                    },
                }),
                encoding="utf-8",
            )
            report_pkg = inspect_mv_compatibility(
                built_pkg["content_root"],
                approved_window_file=built_pkg["approved_window_path"],
            )
            with self.assertRaisesRegex(ValueError, "independent"):
                export_mv_compatibility_package(
                    report_pkg, pkg / "out", config_file=cfg_pkg
                )
            with self.assertRaisesRegex(ValueError, "independent"):
                export_mv_compatibility_package(report_pkg, pkg)
            self.assertFalse((pkg / "out").exists())

            # original/work layout: outer ow/, ow/original/, and ow/work/ must all be protected.
            ow = base / "ow"
            built_ow = build_synthetic_mv_project(ow, layout="original_work", write_approved_window=True)
            (ow / "package.json").write_text('{"name":"ow-demo"}\n', encoding="utf-8")
            cfg_ow = base / "cfg_ow.json"
            cfg_ow.write_text(
                json.dumps({
                    "engine": "rpgmaker_mv",
                    "game_root": "ow",
                    "rpgmaker_mv": {
                        "source_root": "ow/original",
                        "support_window_file": str(built_ow["approved_window_path"]),
                    },
                }),
                encoding="utf-8",
            )
            report_ow = inspect_mv_compatibility(
                built_ow["content_root"],
                approved_window_file=built_ow["approved_window_path"],
            )
            for blocked_out in (ow / "out", ow / "work" / "out", ow / "original" / "out"):
                with self.subTest(blocked_out=blocked_out.relative_to(base)):
                    with self.assertRaisesRegex(ValueError, "independent"):
                        export_mv_compatibility_package(
                            report_ow, blocked_out, config_file=cfg_ow
                        )
                    self.assertFalse(blocked_out.exists())

            # Independent sibling report dir remains writable.
            ok_out = base / "independent-report"
            artifacts = export_mv_compatibility_package(
                report_ow, ok_out, config_file=cfg_ow
            )
            self.assertTrue(Path(artifacts["report_path"]).is_file())
            self.assertEqual(
                json.loads((ow / "package.json").read_text(encoding="utf-8")),
                {"name": "ow-demo"},
            )

    def test_plugin_target_header_rules_and_dual_target_merge(self):
        from engine_adapters.mv_compatibility import (
            extract_plugin_target_declarations,
            is_mz_only_plugin_target,
        )

        # Legal / non-MZ-only forms
        non_blocking_cases = {
            "help_prose": "/*:\n * @plugindesc Safe\n * @help\n * Example: @target MZ\n */\n",
            "ordinary_block_comment": "/* Normal comment @target MZ */\n",
            "line_comment": "// @target MZ\n",
            "js_string_literal": 'var s = "/*: @target MZ */";\n',
            "js_template_literal": "var s = `/*: @target MZ */`;\n",
            "plugindesc_mention": "/*:\n * @plugindesc Ported, ignore @target MZ\n * @desc notes @target MZ\n */\n",
            "dual_two_lines": "/*:\n * @target MV\n * @target MZ\n */\n",
            "dual_inline": "/*: @target MV @target MZ */\n",
            "dual_two_blocks": "/*: @target MV */\n/*:ja @target MZ */\n",
        }
        for name, js_text in non_blocking_cases.items():
            with self.subTest(legal=name):
                decls = extract_plugin_target_declarations(js_text, f"js/plugins/{name}.js")
                self.assertFalse(is_mz_only_plugin_target(decls), f"{name}: {decls}")

        # Illegal / MZ-only forms
        blocking_cases = {
            "no_leading_star": "/*:\n@target MZ\n*/\n",
            "multi_block_same_line": "/* note */ /*: @target MZ */\n",
            "mid_line_code_then_header": "var x = 1; /*: @target MZ */\n",
            "inline_with_mv_word": "/*: @target MZ @plugindesc Ported from MV */\n",
            "semicolon": "/*:\n * @target MZ;\n */\n",
            "past_line_200": "/*:\n" + " * param filler\n" * 204 + " * @target MZ\n */\n",
            "unclosed_header": "/*:\n * @target MZ\n",
        }
        for name, js_text in blocking_cases.items():
            with self.subTest(illegal=name):
                decls = extract_plugin_target_declarations(js_text, f"js/plugins/{name}.js")
                self.assertTrue(is_mz_only_plugin_target(decls), f"{name}: {decls}")

    def test_js_lexer_handles_regexes_strings_templates_and_conservative_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # Regex literals with /* and // plus fake MZ string literals must NOT break MV detection.
            valid_core = (
                "// rpg_core.js v1.6.1\n"
                "var r1 = /foo\\/*bar/g;\n"
                "var r2 = /https?:\\/\\//;\n"
                "var r3 = /[/*]/g;\n"
                "var s1 = \"Utils.RPGMAKER_NAME = 'MZ'\";\n"
                "var s2 = 'Utils.RPGMAKER_VERSION = \"1.8.0\"';\n"
                "var t1 = `Utils.RPGMAKER_NAME = 'MZ'`;\n"
                "Utils.RPGMAKER_NAME = 'MV';\n"
                "Utils.RPGMAKER_VERSION = '1.6.1';\n"
            ).encode("utf-8")
            ok_dir = base / "lexer-ok"
            built = build_synthetic_mv_project(
                ok_dir,
                extra_files={"js/rpg_core.js": valid_core},
                write_approved_window=True,
            )
            win_data = json.loads(built["approved_window_path"].read_text(encoding="utf-8"))
            win_data["material_sha256"]["js/rpg_core.js"] = sha256_bytes(valid_core)
            built["approved_window_path"].write_text(json.dumps(win_data), encoding="utf-8")
            r_ok = inspect_mv_compatibility(ok_dir, approved_window_file=built["approved_window_path"])
            self.assertEqual(r_ok["compatibility_status"], STATUS_VERIFIED)
            self.assertFalse(r_ok["engine_assessment"]["mv_mz_mixed"])
            self.assertEqual(r_ok["core_summary"]["resolved_version"], "1.6.1")

            # Genuine MZ assignment inside template expression ${...} IS detected.
            tpl_mz = base / "tpl-mz"
            build_synthetic_mv_project(
                tpl_mz,
                extra_files={
                    "js/rpg_core.js": (
                        b"Utils.RPGMAKER_NAME = 'MV';\n"
                        b"var x = `${Utils.RPGMAKER_NAME = 'MZ'}`;\n"
                    )
                },
            )
            r_tpl = inspect_mv_compatibility(tpl_mz)
            self.assertEqual(r_tpl["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertTrue(r_tpl["engine_assessment"]["mv_mz_mixed"])

            # Non-literal assignment and unterminated comment fail conservatively.
            non_lit = base / "non-lit"
            build_synthetic_mv_project(
                non_lit,
                extra_files={"js/rpg_core.js": b"Utils.RPGMAKER_NAME = getEngine();\n"},
            )
            r_nl = inspect_mv_compatibility(non_lit)
            self.assertEqual(r_nl["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertIn("core.engine_declaration_unresolvable", _finding_codes(r_nl))

            concat_lit = base / "concat-lit"
            build_synthetic_mv_project(
                concat_lit,
                extra_files={"js/rpg_core.js": b"Utils.RPGMAKER_NAME = 'M' + 'V';\n"},
            )
            r_cl = inspect_mv_compatibility(concat_lit)
            self.assertEqual(r_cl["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertIn("core.engine_declaration_unresolvable", _finding_codes(r_cl))

            unterm = base / "unterm"
            build_synthetic_mv_project(
                unterm,
                extra_files={"js/rpg_core.js": b"Utils.RPGMAKER_NAME = 'MV';\n/* unclosed\n"},
            )
            r_unterm = inspect_mv_compatibility(unterm)
            self.assertEqual(r_unterm["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertIn("core.js_lex_unreliable", _finding_codes(r_unterm))

    def test_unregistered_plugin_symlink_is_unsupported_without_reading_outside(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            game = base / "game"
            build_synthetic_mv_project(
                game,
                plugin_files={"js/plugins/NormalExtra.js": b"// regular unregistered plugin\n"},
                write_approved_window=True,
            )
            # Regular unregistered .js file stays non-blocking.
            r_ok = inspect_mv_compatibility(game, approved_window_file=game / "approved-window.json")
            self.assertEqual(r_ok["compatibility_status"], STATUS_VERIFIED)
            self.assertEqual(
                [row["file_rel_path"] for row in r_ok["unregistered_plugin_files"]],
                ["js/plugins/NormalExtra.js"],
            )
            # Symlinked unregistered .js file is unsupported and never read.
            orig_is_symlink = Path.is_symlink

            def fake_symlink(self_path: Path) -> bool:
                if self_path.name == "NormalExtra.js":
                    return True
                return orig_is_symlink(self_path)

            with mock.patch.object(Path, "is_symlink", fake_symlink):
                r_sym = inspect_mv_compatibility(game, approved_window_file=game / "approved-window.json")
            self.assertEqual(r_sym["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertIn("plugin.path_invalid", _finding_codes(r_sym))
            self.assertEqual(r_sym["unregistered_plugin_files"], [])

    def test_approved_window_recursion_error_returns_invalid_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            game = base / "game"
            build_synthetic_mv_project(game)
            win = base / "deep_win.json"
            win.write_text('{"schema_version": 1, "material_sha256": {}, "message_styles": false}', encoding="utf-8")
            with mock.patch("engine_adapters.project_config.json.loads", side_effect=RecursionError("deep window")):
                with self.assertRaisesRegex(ValueError, "cannot be read"):
                    load_approved_support_window(win)
                report = inspect_mv_compatibility(game, approved_window_file=win)
            self.assertEqual(report["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertEqual(report["approved_window"]["status"], "invalid")
            self.assertIn("approved_window.invalid", _finding_codes(report))

    def test_unicode_identifiers_property_division_and_multiline_continuation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            unicode_core = (
                "// rpg_core.js v1.6.1\n"
                "const 変数 = 1;\n"
                "const π = 3.14;\n"
                "const café = 1;\n"
                "const e\u0301 = 2;\n"
                "const a\u200db = 3;\n"
                "const obj = { in: 4, of: 6, if(v) { return v; } };\n"
                "const d1 = obj.in / 2;\n"
                "const d2 = obj?.of / 3;\n"
                "const d3 = obj.if(10) / 2;\n"
                "const foo\u0301Utils = { RPGMAKER_NAME: 'MZ' };\n"
                "foo\u0301Utils.RPGMAKER_NAME = 'MZ';\n"
                "Utils.RPGMAKER_NAME = 'MV'\n"
                "Utils.RPGMAKER_VERSION = '1.6.1'\n"
            ).encode("utf-8")
            unicode_plugin = (
                "/*: @plugindesc 多言語プラグイン @version 1.0 @target MV */\n"
                "const 変数 = 'ok';\n"
                "const π = 3.14159;\n"
                "const café = obj.in / 2;\n"
                "const e\u0301 = obj.if(4) / 2;\n"
            ).encode("utf-8")
            ok_dir = base / "unicode-ok"
            built = build_synthetic_mv_project(
                ok_dir,
                plugins=[{"name": "JP_Helper", "status": True, "parameters": {}}],
                plugin_files={"js/plugins/JP_Helper.js": unicode_plugin},
                extra_files={"js/rpg_core.js": unicode_core},
                write_approved_window=True,
            )
            win_data = json.loads(built["approved_window_path"].read_text(encoding="utf-8"))
            win_data["material_sha256"]["js/rpg_core.js"] = sha256_bytes(unicode_core)
            built["approved_window_path"].write_text(json.dumps(win_data), encoding="utf-8")

            report = inspect_mv_compatibility(ok_dir, approved_window_file=built["approved_window_path"])
            self.assertEqual(report["compatibility_status"], STATUS_VERIFIED)
            self.assertFalse(report["engine_assessment"]["mv_mz_mixed"])
            self.assertEqual(report["core_summary"]["resolved_version"], "1.6.1")
            self.assertNotIn("core.js_lex_unreliable", _finding_codes(report))

            # Corrupted non-ASCII plugins.js fails closed as plugins_registry.parse_error (never AssertionError).
            bad_reg = base / "bad-plugins-jp"
            build_synthetic_mv_project(
                bad_reg,
                plugins_js_bytes="const 変数 = 1; var $plugins = [];\n".encode("utf-8"),
            )
            r_bad_reg = inspect_mv_compatibility(bad_reg)
            self.assertEqual(r_bad_reg["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertIn("plugins_registry.parse_error", _finding_codes(r_bad_reg))

            # Multi-line RHS continuation fails conservatively as unresolvable.
            ml_dir = base / "multiline-concat"
            build_synthetic_mv_project(
                ml_dir,
                extra_files={"js/rpg_core.js": b"Utils.RPGMAKER_NAME = 'M'\n+ 'Z';\n"},
            )
            r_ml = inspect_mv_compatibility(ml_dir)
            self.assertEqual(r_ml["compatibility_status"], STATUS_UNSUPPORTED)
            self.assertIn("core.engine_declaration_unresolvable", _finding_codes(r_ml))


if __name__ == "__main__":
    unittest.main()
