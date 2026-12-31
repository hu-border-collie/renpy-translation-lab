"""Check static imports without importing production modules (issue #760)."""

from __future__ import annotations

import ast
from collections import defaultdict
from importlib.util import resolve_name
from pathlib import Path
import subprocess
import unittest

from tests.tooling.import_baseline import BASELINE


ROOT = Path(__file__).resolve().parents[2]
ENTRY_POINTS = {"gemini_translate", "gemini_translate_batch", "translator_runtime", "extract_relations"}
LOWER = {"providers", "engine_adapters", "quality_review"}
CHECKED = LOWER | {"foundation", "execution", "gui_qt"}


def _rule(package, target, local_roots):
    root = target.partition(".")[0]
    if package == "foundation":
        if root in local_roots and root != "foundation":
            return "foundation -> upper layer"
    elif package in LOWER and root == "execution":
        return "lower layer -> execution"
    elif package in CHECKED and root in ENTRY_POINTS:
        return "package -> entry point/runtime"
    return None


def _imports(path, source, modules):
    """Resolve relative imports and count one from statement per distinct module."""
    package = path.rpartition("/")[0].replace("/", ".")
    for node in ast.walk(ast.parse(source, filename=path)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, alias.lineno
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            # 'from execution import foo' may name a submodule or a re-export.
            targets = set()
            for alias in node.names:
                child = f"{base}.{alias.name}"
                targets.add(child if child in modules else base)
            for target in sorted(targets):
                yield target, node.lineno


def _violations(paths, read, baseline):
    modules = {p.removesuffix(".py").removesuffix("/__init__").replace("/", ".") for p in paths}
    roots = {name.partition(".")[0] for name in modules}
    occurrences = defaultdict(list)
    for path in sorted(paths):
        package = path.partition("/")[0]
        if package not in CHECKED:
            continue
        for target, line in _imports(path, read(path), modules):
            if _rule(package, target, roots):
                occurrences[path, target].append(line)

    limits = {}
    for path, target, count, note in baseline:
        if (path, target) in limits or type(count) is not int or count < 1 or not note.strip():
            raise ValueError(f"Invalid or duplicate import exception: {path} -> {target}")
        limits[path, target] = count

    errors = []
    for path, target in sorted(occurrences.keys() | limits.keys()):
        lines = sorted(occurrences[path, target])
        expected = limits.get((path, target), 0)
        if len(lines) == expected:
            continue
        rule = _rule(path.partition("/")[0], target, roots) or "obsolete rule"
        locations = ",".join(map(str, lines)) or "-"
        action = "remove excess imports" if len(lines) > expected else "shrink or remove baseline"
        errors.append(f"{path}:{locations} -> {target} [{rule}] "
                      f"actual={len(lines)}, baseline={expected}: {action}")
    return errors


class ArchitectureBoundaries(unittest.TestCase):
    def test_tracked_production_imports(self):
        tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "*.py"], cwd=ROOT)
        paths = set(tracked.decode("utf-8").split("\0")) - {""}
        self.assertFalse(CHECKED - {p.partition("/")[0] for p in paths})
        errors = _violations(paths, lambda path: (ROOT / path).read_bytes(), BASELINE)
        if errors:
            self.fail("\n" + "\n".join(errors))

    def test_static_edges_include_delayed_and_type_only_imports(self):
        files = {
            "foundation/io.py": "import os, gui_qt.app as ui\n",
            "providers/api.py": "def load():\n    from execution import jobs as j\n",
            "engine_adapters/a.py": "if TYPE_CHECKING:\n    import translator_runtime as rt\n",
            "quality_review/b.py": "from execution.jobs import A, B as C\n",
            "execution/jobs.py": "from gemini_translate_batch import check_results\n",
            "gui_qt/app.py": "import gemini_translate\n",
        }
        errors = _violations(files, files.__getitem__, ())
        self.assertEqual(len(errors), 6)
        report = "\n".join(errors)
        self.assertIn("foundation/io.py:1 -> gui_qt.app [foundation -> upper layer]", report)
        self.assertIn("providers/api.py:2 -> execution.jobs [lower layer -> execution]", report)
        self.assertIn("engine_adapters/a.py:2 -> translator_runtime [package -> entry point/runtime]", report)
        self.assertIn("quality_review/b.py:1 -> execution.jobs [lower layer -> execution] actual=1", report)

    def test_relative_imports_shared_types_and_process_invocation(self):
        files = {
            "foundation/sub/io.py": "from .. import common as c\n",
            "foundation/common.py": "import pathlib\n",
            "engine_adapters/a.py": "from quality_review.translation_core import TranslationUnit\n",
            "gui_qt/app.py": "process.start('python', ['gemini_translate_batch.py'])\n"
                             "# import translator_runtime\nraise RuntimeError('never execute')\n",
            "tests/helper.py": "not parsed!",
        }
        self.assertEqual(_violations(files, files.__getitem__, ()), [])
        path = "foundation/sub/io.py"
        self.assertEqual(list(_imports(path, files[path], {"foundation.common"})), [("foundation.common", 1)])

    def test_exception_cannot_move_grow_or_remain_unused(self):
        path = "execution/job.py"
        edge = "import translator_runtime\n"
        baseline = [(path, "translator_runtime", 1, "legacy settings until injection")]

        def check(files):
            return _violations(files, files.__getitem__, baseline)

        self.assertEqual(check({path: "\n\n" + edge}), [])
        self.assertIn("job.py:1,2 -> translator_runtime", check({path: edge * 2})[0])
        self.assertIn("shrink or remove baseline", check({path: ""})[0])
        self.assertEqual(len(check({"execution/other.py": edge})), 2)
        self.assertEqual(len(check({path: "import gemini_translate_batch"})), 2)
        too_high = [(path, "translator_runtime", 2, "legacy settings until injection")]
        self.assertIn("actual=1, baseline=2", _violations([path], lambda _: edge, too_high)[0])
