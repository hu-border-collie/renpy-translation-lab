"""Original inert synthetic MV fixtures for compatibility investigation tests.

No real/commercial game assets or executable scripts are included. Every JS
file contains comments or inert test markers (including ``throw`` guards that
would fail loudly if any code ever tried to execute them).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from engine_adapters.rpgmaker_mv import CORE_FILES


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def snapshot_tree(root: Path) -> dict[str, str]:
    """Record SHA-256 digests of every file under ``root`` for immutability assertions."""
    root = root.resolve()
    return {
        path.relative_to(root).as_posix(): sha256_bytes(path.read_bytes())
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def build_synthetic_mv_project(
    root: Path,
    *,
    layout: str = "direct",
    core_header_version: str = "1.6.1",
    core_runtime_version: str = "1.6.1",
    core_header_overrides: Mapping[str, str] | None = None,
    plugins: Sequence[Mapping[str, Any]] | None = None,
    plugin_files: Mapping[str, bytes] | None = None,
    plugins_js_bytes: bytes | None = None,
    extra_files: Mapping[str, bytes] | None = None,
    write_approved_window: bool = False,
    approved_window_path: Path | None = None,
    include_data_baseline: bool = True,
    include_never_execute_guard: bool = True,
) -> dict[str, Any]:
    """Create a purely synthetic, inert MV game tree and optional approved window."""
    root = root.resolve()
    if layout == "direct":
        content_root = root
    elif layout == "www":
        content_root = root / "www"
    elif layout == "original_work":
        (root / "original").mkdir(parents=True, exist_ok=True)
        content_root = root / "work" / "www"
    else:
        raise ValueError(f"Unsupported synthetic layout: {layout}")
    content_root.mkdir(parents=True, exist_ok=True)

    guard = b'// Static-only guard; must never execute.\nif (false) { throw new Error("must never execute"); }\n'
    overrides = dict(core_header_overrides or {})
    materials: dict[str, bytes] = {}
    for rel_path in CORE_FILES:
        name = Path(rel_path).name
        header_ver = overrides.get(rel_path, core_header_version)
        body = (
            f"//=============================================================================\n"
            f"// {name} v{header_ver}\n"
            f"//=============================================================================\n"
        ).encode("utf-8")
        if include_never_execute_guard:
            body += guard
        if rel_path == "js/rpg_core.js":
            body += (
                f"Utils.RPGMAKER_NAME = 'MV';\n"
                f"Utils.RPGMAKER_VERSION = '{core_runtime_version}';\n"
            ).encode("utf-8")
        materials[rel_path] = body

    if plugins is None:
        plugin_entries: list[dict[str, Any]] = [
            {
                "name": "GALV_MessageStyles",
                "status": True,
                "description": "Original synthetic popup marker.",
                "parameters": {"FontSize": "28"},
            }
        ]
    else:
        plugin_entries = [dict(item) for item in plugins]

    if plugins_js_bytes is not None:
        materials["js/plugins.js"] = plugins_js_bytes
    else:
        materials["js/plugins.js"] = (
            "// Generated synthetic plugin registry.\n"
            "var $plugins =\n"
            + json.dumps(plugin_entries, ensure_ascii=False, indent=2)
            + ";\n"
        ).encode("utf-8")

    explicit_files = dict(plugin_files or {})
    for entry in plugin_entries:
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            continue
        rel_path = f"js/plugins/{name}.js"
        if rel_path in explicit_files:
            if explicit_files[rel_path] is not None:
                materials[rel_path] = explicit_files[rel_path]
            continue
        if name == "GALV_MessageStyles":
            materials[rel_path] = (
                b"/*: @plugindesc Synthetic MessageStyles @version 2.8 @target MV */\n"
                + (guard if include_never_execute_guard else b"")
                + b"// Window_Message convertEscapeCharacters\n"
            )
        else:
            materials[rel_path] = (
                f"/*: @plugindesc Synthetic plugin {name} @version 1.0 @target MV */\n"
            ).encode("utf-8") + (guard if include_never_execute_guard else b"")

    for rel_path, content in explicit_files.items():
        if rel_path not in materials and content is not None:
            materials[rel_path] = content

    for rel_path, content in materials.items():
        target = content_root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    if extra_files:
        for rel_path, content in extra_files.items():
            target = content_root / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)

    if include_data_baseline:
        data_dir = content_root / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "CommonEvents.json").write_text("[null]\n", encoding="utf-8")
        (data_dir / "Map001.json").write_text(
            json.dumps({"events": [None]}, ensure_ascii=False),
            encoding="utf-8",
        )

    window_path: Path | None = None
    if write_approved_window:
        window_path = approved_window_path or (root / "approved-window.json")
        window_path.parent.mkdir(parents=True, exist_ok=True)
        window_materials = {
            rel: sha256_bytes(content)
            for rel, content in sorted(materials.items())
            if rel in (*CORE_FILES, "js/plugins.js")
            or rel in {f"js/plugins/{e['name']}.js" for e in plugin_entries if isinstance(e.get("name"), str)}
        }
        message_styles = any(
            e.get("name") == "GALV_MessageStyles" and e.get("status") is True
            for e in plugin_entries
        )
        window_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "material_sha256": window_materials,
                    "message_styles": message_styles,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    return {
        "input_root": root,
        "content_root": content_root,
        "approved_window_path": window_path,
        "materials": materials,
        "plugins": plugin_entries,
    }
