"""Tests for GUI games registry view helpers."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gui_qt.widgets.games_registry_view import (
    REGISTRY_SORT_NAME_DESC,
    REGISTRY_STATUS_SUMMARY_MAX_CHARS,
    REGISTRY_STATUS_TOOLTIP_MAX_CHARS,
    RegistryRow,
    compact_registry_summary,
    count_undiscovered_projects,
    filter_and_sort_registry_rows,
    find_project_id_for_game_root,
    format_registry_status_message,
    format_registry_status_tooltip,
    load_registry_preferences,
    load_registry_rows,
    registry_row_from_project,
    row_matches_game_root,
)
from execution import games_registry as registry
from tests.support.runtime_test_isolation import isolate_developer_translator_config


class GuiGamesRegistryViewTests(unittest.TestCase):
    def test_load_registry_rows_sorts_by_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            payload = {
                "projects": [
                    {"id": "b", "name": "Beta", "path": "Game_Beta"},
                    {"id": "a", "name": "Alpha", "path": "Game_Alpha"},
                ]
            }
            registry_path = workspace / registry.REGISTRY_FILENAME
            registry_path.write_text(json.dumps(payload), encoding="utf-8")

            rows, _ = load_registry_rows(workspace_root=workspace, registry_path=registry_path)
            self.assertEqual([row.name for row in rows], ["Alpha", "Beta"])

    def test_load_registry_rows_reports_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            rows, message = load_registry_rows(workspace_root=workspace)
            self.assertEqual(rows, [])
            self.assertIn("未找到", message)
            self.assertIn("扫描新项目", message)

    def test_load_registry_rows_reports_unset_workspace(self):
        from unittest import mock

        with mock.patch(
            "gui_qt.widgets.games_registry_view.default_workspace_root",
            return_value=None,
        ):
            rows, message = load_registry_rows(workspace_root=None)
        self.assertEqual(rows, [])
        self.assertIn("工作区未设置", message)

    def test_registry_row_uses_layout_status_or_auto_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            row = registry_row_from_project(
                workspace,
                {
                    "id": "demo",
                    "name": "Example",
                    "path": "Game_Example",
                    "auto": {"doctor_layout": "ready"},
                },
            )
            self.assertEqual(row.layout_status, "就绪")

    def test_registry_row_resolves_nested_work_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            project_root = workspace / "Game_Example"
            (project_root / "work").mkdir(parents=True)
            (project_root / "original" / "game").mkdir(parents=True)

            row = registry_row_from_project(
                workspace,
                {"id": "demo", "name": "Example", "path": "Game_Example"},
            )
            self.assertTrue(row.work_dir.endswith("/work") or row.work_dir.endswith("\\work"))

    def test_row_matches_game_root_compares_normalized_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp) / "Game_Example" / "work"
            work_dir.mkdir(parents=True)
            row = RegistryRow(
                project_id="demo",
                name="Example",
                path="Game_Example",
                version="1.0",
                layout_status="ready",
                play_status="待确认",
                translation_status="待翻译",
                notes="",
                engine="renpy",
                in_renpy_pipeline=True,
                work_dir=str(work_dir),
            )
            self.assertTrue(row_matches_game_root(row, work_dir))

    def test_filter_and_sort_registry_rows(self):
        rows = [
            RegistryRow(
                project_id="b",
                name="Beta",
                path="Game_Beta",
                version="1.0",
                layout_status="ready",
                play_status="待确认",
                translation_status="待翻译",
                notes="",
                engine="renpy",
                in_renpy_pipeline=True,
                work_dir="",
            ),
            RegistryRow(
                project_id="a",
                name="Alpha",
                path="Game_Alpha",
                version="1.0",
                layout_status="ready",
                play_status="待确认",
                translation_status="已完成",
                notes="术语",
                engine="unity",
                in_renpy_pipeline=False,
                work_dir="",
            ),
        ]
        filtered = filter_and_sort_registry_rows(
            rows,
            search_text="术语",
            engine_filter="unity",
            sort_key=REGISTRY_SORT_NAME_DESC,
        )
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].name, "Alpha")

    def test_registry_view_helpers_handle_permission_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            registry_path = workspace / registry.REGISTRY_FILENAME
            registry_path.write_text('{"projects": []}', encoding="utf-8")
            game_root = workspace / "Game_Demo" / "work"
            game_root.mkdir(parents=True)

            with mock.patch(
                "gui_qt.widgets.games_registry_view.load_registry",
                side_effect=PermissionError("denied"),
            ):
                self.assertEqual(
                    load_registry_preferences(
                        workspace_root=workspace,
                        registry_path=registry_path,
                    ),
                    {},
                )
                self.assertIsNone(
                    find_project_id_for_game_root(
                        workspace_root=workspace,
                        game_root=game_root,
                        registry_path=registry_path,
                    )
                )
                self.assertEqual(
                    count_undiscovered_projects(
                        workspace_root=workspace,
                        registry_path=registry_path,
                    ),
                    0,
                )
                rows, message = load_registry_rows(
                    workspace_root=workspace,
                    registry_path=registry_path,
                )
                self.assertEqual(rows, [])
                self.assertIn("无法读取", message)

    def test_registry_view_helpers_handle_malformed_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            registry_path = workspace / registry.REGISTRY_FILENAME
            registry_path.write_text("{bad json", encoding="utf-8")
            game_root = workspace / "Game_Demo" / "work"
            game_root.mkdir(parents=True)

            self.assertEqual(
                load_registry_preferences(
                    workspace_root=workspace,
                    registry_path=registry_path,
                ),
                {},
            )
            self.assertIsNone(
                find_project_id_for_game_root(
                    workspace_root=workspace,
                    game_root=game_root,
                    registry_path=registry_path,
                )
            )
            self.assertEqual(
                count_undiscovered_projects(
                    workspace_root=workspace,
                    registry_path=registry_path,
                ),
                0,
            )
            rows, message = load_registry_rows(
                workspace_root=workspace,
                registry_path=registry_path,
            )
            self.assertEqual(rows, [])
            self.assertIn("无法读取", message)

    def test_compact_registry_summary_collapses_whitespace_and_truncates(self):
        self.assertEqual(compact_registry_summary("  短摘要  "), "短摘要")
        self.assertEqual(compact_registry_summary("第一行\n  第二行\t第三行"), "第一行 第二行 第三行")
        long_text = "2026-12-06：完成" + "很长的更新记录" * 20
        compacted = compact_registry_summary(long_text)
        self.assertLessEqual(len(compacted), REGISTRY_STATUS_SUMMARY_MAX_CHARS)
        self.assertTrue(compacted.endswith("…"))

    def test_format_registry_status_message_bounds_summary_and_supports_filtered_counts(self):
        self.assertEqual(format_registry_status_message(0, "ignored"), "工作区项目总览：暂无记录。")
        self.assertEqual(
            format_registry_status_message(2, "ignored", missing_message="工作区未设置。"),
            "工作区未设置。",
        )
        long_summary = "2026-12-06：归档项目并完成全量校对与构建；" * 6
        full_msg = format_registry_status_message(52, long_summary)
        self.assertTrue(full_msg.startswith("工作区项目总览：共 52 个项目。 "))
        self.assertTrue(full_msg.endswith("…"))
        self.assertLessEqual(
            len(full_msg),
            len("工作区项目总览：共 52 个项目。 ") + REGISTRY_STATUS_SUMMARY_MAX_CHARS,
        )

        filtered_msg = format_registry_status_message(52, long_summary, visible_count=3)
        self.assertTrue(filtered_msg.startswith("工作区项目总览：显示 3 / 52 个项目。 "))
        self.assertTrue(filtered_msg.endswith("…"))

    def test_format_registry_status_tooltip_wraps_and_caps_long_summary(self):
        long_summary = "2026-12-06：按 D&D 5e 官方译名统一术语并重新打包验证。" * 30
        tooltip = format_registry_status_tooltip(long_summary)
        self.assertIn("\n", tooltip)
        self.assertTrue(tooltip.endswith("…"))
        self.assertLessEqual(
            len(tooltip.replace("\n", " ")),
            REGISTRY_STATUS_TOOLTIP_MAX_CHARS,
        )

    def test_isolate_developer_translator_config_isolates_default_workspace_root(self):
        isolated_config = isolate_developer_translator_config()
        self.assertEqual(registry.translator_config_path(), isolated_config)
        self.assertIsNone(registry.default_workspace_root())
        with tempfile.TemporaryDirectory() as tmp:
            explicit_root = Path(tmp)
            self.assertEqual(
                registry.translator_config_path(explicit_root),
                explicit_root / "translator_config.json",
            )


if __name__ == "__main__":
    unittest.main()