"""Unit coverage for the offline SugarCube revision input format."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from execution.sugarcube_revisions import read_patch


class SugarCubeRevisionPatchTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_load_utf8_bom_array_and_jsonl_with_literal_unicode(self):
        rows = [{"candidate_id": "one", "translated_text": "译文\u2028保留", "reason": "人工确认"},
                {"candidate_id": "two", "translated_text": "另一条"}]
        array, jsonl = self.root / "patch.json", self.root / "patch.jsonl"
        array.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8-sig")
        jsonl.write_text("\n\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8-sig")
        self.assertEqual(read_patch(array), rows)
        self.assertEqual(read_patch(jsonl), rows)

    def test_reject_wrong_json_root_and_report_invalid_jsonl_line(self):
        array, jsonl = self.root / "patch.json", self.root / "patch.jsonl"
        array.write_text("{}", encoding="utf-8")
        jsonl.write_text("{}\n\n{\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "must be an array"):
            read_patch(array)
        with self.assertRaisesRegex(ValueError, "at line 3"):
            read_patch(jsonl)

    def test_reject_duplicate_fields_in_each_patch_format(self):
        for name in ("candidate_id", "translated_text", "reason"):
            obj = f'{{"{name}": "one", "{name}": "two"}}'
            for suffix, contents in ((".json", f"[{obj}]"), (".jsonl", f"\n{obj}\n")):
                with self.subTest(field=name, suffix=suffix):
                    path = self.root / f"patch{suffix}"
                    path.write_text(contents, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, f"Duplicate key '{name}'"):
                        read_patch(path)
