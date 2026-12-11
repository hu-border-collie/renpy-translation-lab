"""Offline contract checks for the stock SugarCube 2.37.3 UI table."""

from collections import Counter
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

from engine_adapters import SugarCubeAdapter
from engine_adapters.contracts import ProjectDiscoveryRequest
from engine_adapters.sugarcube_l10n import _SIMPLIFIED_CHINESE, localize_builtin_ui
from engine_adapters.sugarcube_markup import read_story
from tests.support.sugarcube_l10n_fixture import ENGLISH_TABLE, RUNTIME_TAG, fixture_runtime_digests


_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "sugarcube_2373" / "short_event.html"
# Keys from the official v2.37.3 src/l10n/strings.js and published Twine 2 runtime.
_UPSTREAM_KEYS = """
textAbort textAborting textCancel textClear textClose textDelete textExport textIdentity textImport
textLoad textOff textOk textOn textSave textTurn errorNonexistentPassage warningNoStorage
warningNoWebStorage warningDegraded warningNoSaves saveErrorDisallowed saveErrorDecodeFail
saveErrorDiskLoadFail saveErrorIdMismatch saveErrorInvalidData saveErrorLoadTooEarly saveErrorNonexistent
uiBarLabelToggle uiBarLabelBackward uiBarLabelForward uiBarLabelJumpto alertTitle restartTitle restartMesgPrompt
continueTitle savesTitle savesHeaderBrowser savesHeaderDisk savesLabelBrowserClear savesLabelBrowserExport
savesLabelBrowserImport savesLabelDiskLoad savesLabelDiskSave savesTextBrowserAuto savesTextBrowserSlot
savesTextNoDate settingsTitle settingsTextReset errorViewTitle errorViewLabelToggle debugBarLabelToggle
debugBarLabelViewsToggle debugBarLabelWatchAdd debugBarLabelWatchAll debugBarLabelWatchClear
debugBarLabelWatchDelete debugBarLabelWatchPlaceholder debugBarLabelPassagePlaceholder debugBarLabelPassagePlay
debugBarLabelWatchToggle debugBarMesgNoWatches debugBarTextAdd debugBarTextPassage debugBarTextViews
debugBarTextWatch macroBackText macroReturnText autoloadTitle autoloadMesgPrompt autoloadTextCancel
autoloadTextOk jumptoTitle jumptoMesgUnavailable shareTitle
""".split()


class SugarCubeBuiltinUiTests(unittest.TestCase):
    def setUp(self):
        self.story = _FIXTURE.read_bytes().decode("utf-8")

    def with_scripts(self, *scripts):
        return self.story.replace("</body>", "\r\n".join(scripts) + "\r\n</body>", 1)

    def test_translation_table_has_all_keys_and_matches_upstream_placeholder_multisets(self):
        self.assertEqual(len(_UPSTREAM_KEYS), 74)
        self.assertCountEqual(_SIMPLIFIED_CHINESE, _UPSTREAM_KEYS)
        upstream_tokens = {key: ["{textIdentity}"] for key in (
            "warningNoWebStorage", "warningDegraded", "saveErrorIdMismatch", "uiBarLabelBackward",
            "uiBarLabelForward", "uiBarLabelJumpto",
        )}
        upstream_tokens["errorNonexistentPassage"] = ["{passage}"]
        for key, value in _SIMPLIFIED_CHINESE.items():
            with self.subTest(key=key):
                self.assertTrue(value.strip())
                self.assertEqual(Counter(re.findall(r"\{[^{}]*\}", value)), Counter(upstream_tokens.get(key, [])))

    def test_stock_runtime_replaces_only_the_table_and_is_idempotent(self):
        fake = '<script id="unrelated">var data = {textSave:"Save"};</script>'
        commented = f"<!--{RUNTIME_TAG}-->"
        titled = RUNTIME_TAG.replace("Lantern Workshop", r'Workshop \"after dark\"')
        source = self.with_scripts(fake, commented, titled)
        with fixture_runtime_digests():
            localized = localize_builtin_ui(source, "zh-Hans")
            self.assertEqual(localize_builtin_ui(localized, "schinese"), localized)
        start = localized.rindex(",l10nStrings=") + len(",l10nStrings=")
        end = localized.index(",Config=(", start)
        self.assertEqual(localized[:start] + ENGLISH_TABLE + localized[end:], source)
        self.assertIn(r'textSave:"\u5b58\u6863"', localized[start:end])
        self.assertEqual(read_story(localized).passages, read_story(source).passages)

    def test_empty_passage_results_preserve_the_full_export_bytes(self):
        source = b"\xef\xbb\xbf" + self.with_scripts(RUNTIME_TAG).encode("utf-8")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "source.html"
            path.write_bytes(source)
            adapter = SugarCubeAdapter()
            project = adapter.discover_project(ProjectDiscoveryRequest(str(path), "", "schinese"))
            preview = adapter.render_html(project, (), project.source_documents, localize_builtin_ui=True)
            self.assertEqual(preview, source)

    def test_missing_duplicate_external_or_modified_runtime_is_rejected(self):
        cases = (
            (self.story, "one inline"),
            (self.with_scripts(RUNTIME_TAG, RUNTIME_TAG), "one inline"),
            (self.with_scripts(RUNTIME_TAG.replace("<script ", '<script src="format.js" ')), "one inline"),
            (self.with_scripts(RUNTIME_TAG.replace('id="script-sugarcube"', 'id="script-sugarcube" id="other"')), "one inline"),
            (self.with_scripts(RUNTIME_TAG.replace("<script ", "<script nomodule ")), "one inline"),
            (self.with_scripts(RUNTIME_TAG.replace("l10nStrings", "customStrings")), "standard l10nStrings"),
            (self.with_scripts(RUNTIME_TAG.replace("sentinel=1", "sentinel=2")), "stock 2.37.3"),
            (self.with_scripts(RUNTIME_TAG.replace('textSave:"Save"', 'textSave:"Custom"')), "stock English"),
        )
        with fixture_runtime_digests():
            for source, error in cases:
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    localize_builtin_ui(source, "schinese")
            with self.assertRaisesRegex(ValueError, "Simplified Chinese only"):
                localize_builtin_ui(self.with_scripts(RUNTIME_TAG), "japanese")
