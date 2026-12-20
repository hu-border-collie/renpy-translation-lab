import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import download_gui_fonts


class DownloadGuiFontsTests(unittest.TestCase):
    def test_verify_accepts_matching_digest(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "font.ttf"
            path.write_bytes(b"font data")
            expected = hashlib.sha256(b"font data").hexdigest()
            download_gui_fonts._verify(path, expected, "test font")

    def test_verify_rejects_mismatched_digest(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "font.ttf"
            path.write_bytes(b"font data")
            with self.assertRaises(download_gui_fonts.FontInstallError):
                download_gui_fonts._verify(path, "0" * 64, "test font")

    def test_archive_tool_requires_supported_extractor(self):
        with mock.patch("scripts.download_gui_fonts.shutil.which", return_value=None):
            with self.assertRaises(download_gui_fonts.FontInstallError) as ctx:
                download_gui_fonts._archive_tool()
        message = str(ctx.exception)
        self.assertIn("bsdtar", message)
        self.assertIn("libarchive-tools", message)

    def test_tool_supports_rar_accepts_bsdtar_and_libarchive(self):
        with mock.patch(
            "scripts.download_gui_fonts._tool_version_text",
            return_value="bsdtar 3.6.2 - libarchive 3.6.2 zlib/...",
        ):
            self.assertTrue(download_gui_fonts._tool_supports_rar("/usr/bin/bsdtar"))
            self.assertTrue(download_gui_fonts._tool_supports_rar("/usr/bin/tar"))

    def test_tool_supports_rar_rejects_gnu_tar(self):
        with mock.patch(
            "scripts.download_gui_fonts._tool_version_text",
            return_value="tar (GNU tar) 1.34\nCopyright (C) 2021 Free Software Foundation, Inc.",
        ):
            self.assertFalse(download_gui_fonts._tool_supports_rar("/usr/bin/tar"))

    def test_archive_tool_rejects_gnu_tar_only_environment(self):
        def fake_which(name):
            if name == "tar":
                return "/usr/bin/tar"
            return None

        with (
            mock.patch("scripts.download_gui_fonts.shutil.which", side_effect=fake_which),
            mock.patch(
                "scripts.download_gui_fonts._tool_version_text",
                return_value="tar (GNU tar) 1.34",
            ),
        ):
            with self.assertRaises(download_gui_fonts.FontInstallError) as ctx:
                download_gui_fonts._archive_tool()
        message = str(ctx.exception)
        self.assertIn("RAR", message)
        self.assertIn("/usr/bin/tar", message)
        self.assertIn("libarchive-tools", message)

    def test_archive_tool_prefers_bsdtar_over_gnu_tar(self):
        def fake_which(name):
            return {
                "bsdtar": "/usr/bin/bsdtar",
                "tar": "/usr/bin/tar",
            }.get(name)

        def fake_version(executable):
            if executable.endswith("bsdtar"):
                return "bsdtar 3.6.2 - libarchive 3.6.2"
            return "tar (GNU tar) 1.34"

        with (
            mock.patch("scripts.download_gui_fonts.shutil.which", side_effect=fake_which),
            mock.patch(
                "scripts.download_gui_fonts._tool_version_text",
                side_effect=fake_version,
            ),
        ):
            self.assertEqual(download_gui_fonts._archive_tool(), "/usr/bin/bsdtar")

    def test_archive_tool_accepts_macos_libarchive_tar(self):
        def fake_which(name):
            if name == "tar":
                return "/usr/bin/tar"
            return None

        with (
            mock.patch("scripts.download_gui_fonts.shutil.which", side_effect=fake_which),
            mock.patch(
                "scripts.download_gui_fonts._tool_version_text",
                return_value="bsdtar 3.5.3 - libarchive 3.5.3 zlib/1.2.11",
            ),
        ):
            self.assertEqual(download_gui_fonts._archive_tool(), "/usr/bin/tar")

    def test_extract_member_without_sha_validates_font_header(self):
        def fake_run(cmd, stdout, stderr, check):
            stdout.write(b"\x00\x01\x00\x00dummy-ttf-bytes")
            return mock.Mock(returncode=0, stderr=b"")

        with tempfile.TemporaryDirectory() as temp_dir:
            archive = Path(temp_dir) / "HarmonyOS-Sans.rar"
            archive.write_bytes(b"rar")
            target = Path(temp_dir) / "HarmonyOS_Sans_SC_Medium.ttf"
            with (
                mock.patch("scripts.download_gui_fonts._archive_tool", return_value="bsdtar"),
                mock.patch("scripts.download_gui_fonts.subprocess.run", side_effect=fake_run),
            ):
                download_gui_fonts._extract_member(
                    archive,
                    "member.ttf",
                    target,
                    expected_sha256=None,
                    label="test weight",
                )
            self.assertTrue(target.is_file())
            self.assertEqual(target.read_bytes(), b"\x00\x01\x00\x00dummy-ttf-bytes")

    def test_extract_member_without_sha_rejects_empty_or_invalid_font(self):
        for payload in (b"", b"not-a-font-header"):
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as temp_dir:
                archive = Path(temp_dir) / "HarmonyOS-Sans.rar"
                archive.write_bytes(b"rar")
                target = Path(temp_dir) / "HarmonyOS_Sans_SC_Bold.ttf"

                def fake_run(cmd, stdout, stderr, check, _payload=payload):
                    stdout.write(_payload)
                    return mock.Mock(returncode=0, stderr=b"")

                with (
                    mock.patch("scripts.download_gui_fonts._archive_tool", return_value="bsdtar"),
                    mock.patch("scripts.download_gui_fonts.subprocess.run", side_effect=fake_run),
                    self.assertRaises(download_gui_fonts.FontInstallError),
                ):
                    download_gui_fonts._extract_member(
                        archive,
                        "member.ttf",
                        target,
                        expected_sha256=None,
                        label="test weight",
                    )
                self.assertFalse(target.exists())

    def test_install_fonts_extracts_regular_weights_and_mono(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dest = Path(temp_dir)
            extracted: list[tuple[str, Path, str | None]] = []

            def fake_download(url, target):
                target.write_bytes(b"payload")

            def fake_extract(archive, member, destination, *, expected_sha256=download_gui_fonts.HARMONYOS_FONT_SHA256, label=""):
                extracted.append((member, destination, expected_sha256))
                destination.write_bytes(b"\x00\x01\x00\x00font")

            with (
                mock.patch("scripts.download_gui_fonts._download", side_effect=fake_download),
                mock.patch("scripts.download_gui_fonts._verify"),
                mock.patch("scripts.download_gui_fonts._extract_member", side_effect=fake_extract),
            ):
                installed = download_gui_fonts.install_fonts(dest)

            self.assertEqual(
                [p.name for p in installed],
                [
                    download_gui_fonts.UI_FONT_FILENAME,
                    *download_gui_fonts.UI_FONT_WEIGHT_FILENAMES,
                    download_gui_fonts.MONO_FONT_FILENAME,
                ],
            )
            self.assertEqual(extracted[0][2], download_gui_fonts.HARMONYOS_FONT_SHA256)
            self.assertIsNone(extracted[1][2])
            self.assertIsNone(extracted[2][2])


if __name__ == "__main__":
    unittest.main()
