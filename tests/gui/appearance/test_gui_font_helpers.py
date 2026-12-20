import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gui_qt.appearance.font_helpers import (
    FONT_SIZE_QSS_TOKENS,
    GuiFontFamilies,
    MONO_FONT_FILENAME,
    MONO_FONT_SELECTORS,
    UI_FONT_FILENAME,
    UI_FONT_SIZE_BADGE_PX,
    UI_FONT_SIZE_BODY_PX,
    UI_FONT_SIZE_HINT_PX,
    UI_FONT_SIZE_ICON_PX,
    UI_FONT_SIZE_MICRO_PX,
    UI_FONT_SIZE_MONO_BODY_PX,
    UI_FONT_SIZE_SECTION_PX,
    UI_FONT_SIZE_SUBTITLE_PX,
    UI_FONT_SIZE_TITLE_PX,
    UI_FONT_WEIGHT_FILENAMES,
    build_font_stylesheet,
    bundled_fonts_dir,
    core_optional_font_files,
    core_optional_fonts_installed,
    load_gui_fonts,
    optional_font_files,
    optional_fonts_installed,
    user_fonts_dir,
)

try:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QLabel, QListWidget, QTextEdit

    from gui_qt.appearance.theme import apply_theme, clear_theme_caches
except ImportError as exc:
    QApplication = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


class GuiFontHelpersTests(unittest.TestCase):
    def setUp(self) -> None:
        self.resources_dir = Path(__file__).resolve().parents[3] / "gui_qt" / "resources"

    def test_bundled_fonts_dir_points_under_resources(self):
        self.assertEqual(bundled_fonts_dir(self.resources_dir), self.resources_dir / "fonts")

    def test_font_license_files_exist(self):
        fonts_dir = bundled_fonts_dir(self.resources_dir)
        self.assertTrue((fonts_dir / "HarmonyOS_Sans_LICENSE.txt").is_file())
        self.assertTrue((fonts_dir / "LXGW_WenKai_OFL.txt").is_file())

    def test_font_size_hierarchy_is_monotonic(self):
        self.assertLess(UI_FONT_SIZE_MICRO_PX, UI_FONT_SIZE_BADGE_PX)
        self.assertLess(UI_FONT_SIZE_BADGE_PX, UI_FONT_SIZE_HINT_PX)
        self.assertGreater(UI_FONT_SIZE_SECTION_PX, UI_FONT_SIZE_BODY_PX)
        self.assertGreater(UI_FONT_SIZE_BODY_PX, UI_FONT_SIZE_HINT_PX)
        self.assertLess(UI_FONT_SIZE_SECTION_PX, UI_FONT_SIZE_SUBTITLE_PX)
        self.assertLess(UI_FONT_SIZE_SUBTITLE_PX, UI_FONT_SIZE_TITLE_PX)
        self.assertLess(UI_FONT_SIZE_TITLE_PX, UI_FONT_SIZE_ICON_PX)
        self.assertEqual(UI_FONT_SIZE_MONO_BODY_PX, 12)
        self.assertEqual(
            set(FONT_SIZE_QSS_TOKENS),
            {
                "font_size_micro",
                "font_size_badge",
                "font_size_hint",
                "font_size_mono",
                "font_size_body",
                "font_size_section",
                "font_size_subtitle",
                "font_size_title",
            },
        )

    def test_user_fonts_dir_honors_override(self):
        with mock.patch.dict(
            "os.environ", {"RENPY_TRANSLATION_LAB_FONT_DIR": "custom-fonts"}
        ):
            self.assertEqual(user_fonts_dir(), Path("custom-fonts"))

    def test_user_fonts_dir_treats_empty_cache_environment_as_unset(self):
        cases = (
            ("win32", "LOCALAPPDATA", Path("home/AppData/Local")),
            ("linux", "XDG_CACHE_HOME", Path("home/.cache")),
        )
        for platform, environment_key, expected_root in cases:
            with self.subTest(platform=platform), mock.patch.dict(
                "os.environ",
                {
                    "RENPY_TRANSLATION_LAB_FONT_DIR": "",
                    environment_key: "",
                },
            ), mock.patch("gui_qt.appearance.font_helpers.sys.platform", platform), mock.patch(
                "gui_qt.appearance.font_helpers.Path.home", return_value=Path("home")
            ):
                self.assertEqual(
                    user_fonts_dir(),
                    expected_root / "renpy-translation-lab" / "fonts",
                )

    def test_build_font_stylesheet_empty_when_no_families(self):
        self.assertEqual(build_font_stylesheet(GuiFontFamilies()), "")

    def test_build_font_stylesheet_includes_loaded_families(self):
        stylesheet = build_font_stylesheet(
            GuiFontFamilies(
                ui_family="HarmonyOS Sans SC",
                mono_family="LXGW WenKai Mono GB",
            )
        )
        self.assertIn("HarmonyOS Sans SC", stylesheet)
        self.assertIn("Segoe UI Variable Text", stylesheet)
        self.assertIn("Microsoft YaHei UI", stylesheet)
        self.assertIn("LXGW WenKai Mono GB", stylesheet)
        self.assertIn("QTextEdit#log_view", stylesheet)
        self.assertNotIn("QTextEdit#workbench_log_view", stylesheet)
        self.assertIn("QLineEdit#global_project_path_edit", stylesheet)
        self.assertIn("QLabel#revision_corpus_result_paths", MONO_FONT_SELECTORS)
        self.assertIn("QLabel#revision_corpus_result_paths", stylesheet)

    def test_all_qss_mono_selectors_are_covered_by_mono_font_selectors(self):
        template = (self.resources_dir / "app_template.qss").read_text(encoding="utf-8")
        # Strip CSS comments so prose never masquerades as selectors.
        template_no_comments = re.sub(r"/\*.*?\*/", "", template, flags=re.DOTALL)
        blocks = re.findall(
            r"([^{}]+)\{((?:[^{}]|\$\{[a-zA-Z0-9_]+\})*)\}",
            template_no_comments,
        )
        mono_ids_in_qss: set[str] = set()
        for header, body in blocks:
            if "monospace;" in body:
                mono_ids_in_qss.update(re.findall(r"#([a-zA-Z0-9_]+)", header))
        self.assertTrue(mono_ids_in_qss)
        covered_ids = {
            sel.split("#", 1)[1] for sel in MONO_FONT_SELECTORS if "#" in sel
        }
        self.assertEqual(mono_ids_in_qss - covered_ids, set())

    def test_load_gui_fonts_falls_back_cleanly_when_optional_fonts_are_missing(self):
        with mock.patch("gui_qt.appearance.font_helpers._load_font_family", return_value="") as load:
            families = load_gui_fonts(self.resources_dir)
        self.assertEqual(families, GuiFontFamilies())
        self.assertEqual(load.call_count, 2)

    def test_load_gui_fonts_loads_supplementary_weights_when_regular_loads(self):
        def fake_load(path: Path) -> str:
            if path.name == UI_FONT_FILENAME:
                return "HarmonyOS Sans SC"
            if path.name in UI_FONT_WEIGHT_FILENAMES:
                return "HarmonyOS Sans SC"
            if path.name == MONO_FONT_FILENAME:
                return "LXGW WenKai Mono GB"
            return ""

        with mock.patch(
            "gui_qt.appearance.font_helpers._load_font_family",
            side_effect=fake_load,
        ) as load:
            families = load_gui_fonts(self.resources_dir)

        self.assertEqual(
            families,
            GuiFontFamilies(
                ui_family="HarmonyOS Sans SC",
                mono_family="LXGW WenKai Mono GB",
            ),
        )
        loaded_names = [call.args[0].name for call in load.call_args_list]
        self.assertEqual(
            loaded_names,
            [UI_FONT_FILENAME, *UI_FONT_WEIGHT_FILENAMES, MONO_FONT_FILENAME],
        )

    def test_optional_font_helpers_distinguish_core_and_full_installs(self):
        with tempfile.TemporaryDirectory() as tmp:
            fonts_dir = Path(tmp)
            with mock.patch.dict(
                "os.environ", {"RENPY_TRANSLATION_LAB_FONT_DIR": str(fonts_dir)}
            ):
                self.assertEqual(len(core_optional_font_files()), 2)
                self.assertEqual(len(optional_font_files()), 2 + len(UI_FONT_WEIGHT_FILENAMES))
                self.assertFalse(core_optional_fonts_installed())
                self.assertFalse(optional_fonts_installed())

                (fonts_dir / UI_FONT_FILENAME).write_bytes(b"ui")
                (fonts_dir / MONO_FONT_FILENAME).write_bytes(b"mono")
                self.assertTrue(core_optional_fonts_installed())
                self.assertFalse(optional_fonts_installed())

                for name in UI_FONT_WEIGHT_FILENAMES:
                    (fonts_dir / name).write_bytes(b"weight")
                self.assertTrue(core_optional_fonts_installed())
                self.assertTrue(optional_fonts_installed())


@unittest.skipIf(QApplication is None, f"GUI dependencies unavailable: {IMPORT_ERROR}")
class GuiFontCascadeRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self._original_stylesheet = self._app.styleSheet()
        clear_theme_caches()

    def tearDown(self) -> None:
        clear_theme_caches()
        self._app.setStyleSheet(self._original_stylesheet)
        self._app.processEvents()

    def test_apply_theme_font_stylesheet_overrides_template_fallbacks(self):
        resources_dir = Path(__file__).resolve().parents[3] / "gui_qt" / "resources"
        loaded = GuiFontFamilies(
            ui_family="HarmonyOS Sans SC",
            mono_family="LXGW WenKai Mono GB",
        )
        with mock.patch("gui_qt.appearance.theme.cached_gui_fonts", return_value=loaded):
            apply_theme(self._app, resources_dir, "light")

        ui_label = QLabel("正文")
        log_view = QTextEdit()
        log_view.setObjectName("log_view")
        api_key_list = QListWidget()
        api_key_list.setObjectName("api_key_list")
        diag_facts = QLabel("facts")
        diag_facts.setObjectName("diagnostics_facts_label")
        corpus_paths = QLabel("paths")
        corpus_paths.setObjectName("revision_corpus_result_paths")
        widgets = (ui_label, log_view, api_key_list, diag_facts, corpus_paths)
        try:
            for widget in widgets:
                widget.ensurePolished()
            self.assertEqual(ui_label.font().family(), "HarmonyOS Sans SC")
            self.assertEqual(log_view.font().family(), "LXGW WenKai Mono GB")
            self.assertEqual(api_key_list.font().family(), "LXGW WenKai Mono GB")
            self.assertEqual(diag_facts.font().family(), "LXGW WenKai Mono GB")
            self.assertEqual(corpus_paths.font().family(), "LXGW WenKai Mono GB")
        finally:
            for widget in widgets:
                widget.deleteLater()


if __name__ == "__main__":
    unittest.main()
