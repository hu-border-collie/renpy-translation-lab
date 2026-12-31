"""Project state management for the GUI.

Responsible for:
- Resolving the location of the CLI scripts (root of the project).
- Managing the current game/work directory.
- Reading and writing configuration files (api_keys.json, translator_config.json)
  while preserving unknown fields.
- Providing paths for logs, manifests, etc.

This module contains **no** translation logic. It is only configuration and path helpers.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from quality_review import durable_quality_ack
from gui_qt.workflows.manifest_lite import (
    manifest_should_use_lite_reader,
    read_manifest_index_fields,
    read_manifest_lite,
)
from foundation.atomic_io import write_latest_manifest_locked
from foundation.project_asset_paths import (
    normalize_relative_project_assets_in_config,
    sync_project_asset_paths_in_config,
)
from foundation.runtime_config_values import LegacyTranslationDefaults, legacy_translation_defaults

from .path_utils import canonical_abs_path, resolve_effective_game_root


class ProjectState:
    """Holds the current project context for the GUI shell."""

    def __init__(self):
        # Resolve the directory that contains gemini_translate_batch.py (the tool root)
        # gui_qt/ -> parent is the root
        gui_qt_dir = Path(__file__).resolve().parent
        self.tool_root: Path = gui_qt_dir.parent

        self.batch_script: Path = self.tool_root / "gemini_translate_batch.py"
        self.sync_script: Path = self.tool_root / "gemini_translate.py"

        self.api_keys_path: Path = self._resolve_api_keys_path()
        self.config_path: Path = self.tool_root / "translator_config.json"

        self._game_root: Path | None = None
        self._game_root_redirect_from: Path | None = None
        self._workspace_root: Path | None = None
        self._manifest_file_cache: dict[str, tuple[int, dict[str, Any]]] = {}
        self._load_workspace_root_from_config()
        self._load_game_root_from_config()

    # --- Path helpers ---

    def get_tool_root(self) -> Path:
        return self.tool_root

    def get_batch_script_path(self) -> Path:
        return self.batch_script

    def get_sync_script_path(self) -> Path:
        return self.sync_script

    def get_cli_root_dir(self) -> Path:
        """Always the tool package root (keys, logs live under the tool)."""
        return self.tool_root

    def get_logs_dir(self) -> Path:
        return self.get_cli_root_dir() / "logs" / "batch_jobs"

    def get_latest_manifest_path(self) -> Path | None:
        latest_file = self.get_logs_dir() / "latest_manifest.txt"
        if latest_file.exists():
            try:
                content = latest_file.read_text(encoding="utf-8").strip()
                if content and Path(content).exists():
                    return Path(content)
            except OSError:
                pass
        return None

    def remember_latest_manifest_path(self, manifest_path: str | Path) -> None:
        latest_file = self.get_logs_dir() / "latest_manifest.txt"
        try:
            latest_file.parent.mkdir(parents=True, exist_ok=True)
            write_latest_manifest_locked(latest_file, str(manifest_path))
        except (OSError, TimeoutError) as exc:
            raise ValueError(f"Failed to update latest manifest pointer: {latest_file}") from exc

    def get_latest_manifest_path_for_mode(
        self,
        game_root: Path,
        work_mode: Any,
    ) -> Path | None:
        from .work_modes import WorkMode, manifest_mode_for_work_mode, normalize_work_mode
        mode = normalize_work_mode(work_mode)
        if mode in {WorkMode.SYNC_KEYWORD_EXTRACTION, WorkMode.SYNC_REVISION}:
            expected = "keyword_extraction" if mode == WorkMode.SYNC_KEYWORD_EXTRACTION else "revision"
            return self._latest_sync_manifest(game_root, expected)
        expected_mode = manifest_mode_for_work_mode(work_mode)
        if expected_mode is None:
            return None
        normalized_game_root = self._normalized_path_text(game_root)

        # Prefer the CLI's current pointer so newly-created jobs are visible
        # immediately even when the broader history index is cached.
        latest = self.get_latest_manifest_path()
        if latest is not None:
            manifest = read_manifest_index_fields(latest)
            if self._manifest_matches(manifest, expected_mode, normalized_game_root):
                return latest
            try:
                if latest.stat().st_size > 0 and not manifest:
                    return None
            except OSError:
                return None

        for _, path, actual_mode, base_dir in self._manifest_history_index():
            if not self._manifest_mode_matches(actual_mode, expected_mode):
                continue
            if base_dir == normalized_game_root:
                return path

        return None

    def _latest_sync_manifest(self, game_root: Path, mode: str) -> Path | None:
        """Find same-project synchronous runs without changing the Batch pointer."""
        directory = self.get_logs_dir().parent / "sync_runs"
        normalized = self._normalized_path_text(game_root)
        candidates = []
        for path in directory.glob("*/manifest.json"):
            fields = read_manifest_index_fields(path)
            if (fields.get("mode") == mode and fields.get("execution") == "sync"
                    and isinstance(fields.get("base_dir"), str)
                    and self._normalized_path_text(fields["base_dir"]) == normalized):
                try:
                    candidates.append((path.stat().st_mtime_ns, path))
                except OSError:
                    continue
        return max(candidates, default=(0, None), key=lambda item: item[0])[1]

    def get_latest_submitted_manifest_path_for_mode(
        self,
        game_root: Path,
        work_mode: Any,
    ) -> Path | None:
        """Return the newest same-project manifest that already has a cloud job."""
        from .work_modes import manifest_mode_for_work_mode

        expected_mode = manifest_mode_for_work_mode(work_mode)
        if expected_mode is None:
            return None
        normalized_game_root = self._normalized_path_text(game_root)

        def has_cloud_job(path: Path) -> bool:
            try:
                manifest = self.load_manifest_file(path, lite=True)
            except ValueError:
                return False
            job_name = manifest.get("job_name")
            return isinstance(job_name, str) and bool(job_name.strip())

        latest = self.get_latest_manifest_path()
        if latest is not None:
            manifest = read_manifest_index_fields(latest)
            if (
                self._manifest_matches(manifest, expected_mode, normalized_game_root)
                and has_cloud_job(latest)
            ):
                return latest

        for _, path, actual_mode, base_dir in self._manifest_history_index():
            if not self._manifest_mode_matches(actual_mode, expected_mode):
                continue
            if base_dir != normalized_game_root:
                continue
            if has_cloud_job(path):
                return path
        return None
    def invalidate_manifest_history_cache(self) -> None:
        self._manifest_history_cache_signature = None
        self._manifest_history_entries = None

    def invalidate_manifest_file_cache(
        self,
        manifest_path: str | Path | None = None,
    ) -> None:
        if manifest_path is None:
            self._manifest_file_cache.clear()
            return
        prefix = self._normalized_path_text(Path(manifest_path)) + "::"
        for key in list(self._manifest_file_cache):
            if key.startswith(prefix):
                del self._manifest_file_cache[key]

    def load_latest_resume_manifest_for_mode(
        self,
        game_root: Path | None,
        work_mode: Any,
    ) -> tuple[Path | None, dict[str, Any] | None]:
        if game_root is None:
            return None, None
        manifest_path = self.get_latest_manifest_path_for_mode(game_root, work_mode)
        if manifest_path is None:
            return None, None
        try:
            manifest = self.load_resume_manifest(
                manifest_path,
                work_mode=work_mode,
            )
        except ValueError:
            return manifest_path, None
        return manifest_path, manifest

    def _manifest_history_index(self) -> list[tuple[int, Path, str, str]]:
        logs_dir = self.get_logs_dir()
        signature = self._manifest_history_signature(logs_dir)
        cached_signature = getattr(self, "_manifest_history_cache_signature", None)
        cached_entries = getattr(self, "_manifest_history_entries", None)
        if cached_signature == signature and cached_entries is not None:
            return cached_entries

        entries: list[tuple[int, Path, str, str]] = []
        if logs_dir.exists():
            for root, _, files in os.walk(logs_dir):
                if "manifest.json" not in files:
                    continue
                path = Path(root) / "manifest.json"
                try:
                    stat = path.stat()
                    manifest = read_manifest_index_fields(path)
                    if not manifest:
                        continue
                    actual_mode = manifest.get("mode", "translation")
                    actual_text = actual_mode.strip() if isinstance(actual_mode, str) else "translation"
                    base_dir = manifest.get("base_dir")
                    if not isinstance(base_dir, str) or not base_dir.strip():
                        continue
                    entries.append((
                        stat.st_mtime_ns,
                        path,
                        actual_text,
                        self._normalized_path_text(base_dir),
                    ))
                except (OSError, ValueError):
                    continue

        entries.sort(key=lambda entry: entry[0], reverse=True)
        self._manifest_history_cache_signature = signature
        self._manifest_history_entries = entries
        return entries

    def _manifest_history_signature(self, logs_dir: Path) -> tuple[str, int | None, int | None]:
        latest_file = logs_dir / "latest_manifest.txt"

        def mtime_ns(path: Path) -> int | None:
            try:
                return path.stat().st_mtime_ns
            except OSError:
                return None

        return (
            self._normalized_path_text(logs_dir),
            mtime_ns(logs_dir),
            mtime_ns(latest_file),
        )

    def _manifest_matches(
        self,
        manifest: dict[str, Any],
        expected_mode: str,
        normalized_game_root: str,
    ) -> bool:
        actual_mode = manifest.get("mode", "translation")
        actual_text = actual_mode.strip() if isinstance(actual_mode, str) else "translation"
        if not self._manifest_mode_matches(actual_text, expected_mode):
            return False
        base_dir = manifest.get("base_dir")
        return (
            isinstance(base_dir, str)
            and bool(base_dir.strip())
            and self._normalized_path_text(base_dir) == normalized_game_root
        )

    def _manifest_mode_matches(self, actual_text: str, expected_mode: str) -> bool:
        if expected_mode == "translation":
            return actual_text in {"", "translation"}
        return actual_text == expected_mode

    def load_manifest_file(
        self,
        manifest_path: str | Path,
        *,
        lite: bool | None = None,
    ) -> dict[str, Any]:
        path = Path(manifest_path)
        if not path.exists():
            manifest: dict[str, Any] = {"_manifest_path": str(path)}
            return manifest

        try:
            stat = path.stat()
        except OSError as exc:
            raise ValueError(f"Failed to read batch manifest: {path}") from exc

        use_lite = (
            manifest_should_use_lite_reader(path)
            if lite is None
            else lite
        )
        cache_key = self._manifest_cache_key(path, lite=use_lite)
        mtime_ns = stat.st_mtime_ns
        cached = self._manifest_file_cache.get(cache_key)
        if cached is not None and cached[0] == mtime_ns:
            # The checked bytes stay fixed while another process reviews warnings.
            return durable_quality_ack.restore(cached[1], path)

        file_size = stat.st_size
        if use_lite:
            manifest = read_manifest_lite(path)
            if not manifest and file_size > 0:
                raise ValueError(f"Failed to read batch manifest: {path}")
        else:
            manifest = self._read_json_object(path, "batch manifest")
        manifest["_manifest_path"] = str(path)
        self._manifest_file_cache[cache_key] = (mtime_ns, manifest)
        return durable_quality_ack.restore(manifest, path)

    def load_resume_manifest(
        self,
        manifest_path: str | Path,
        *,
        work_mode=None,
    ) -> dict[str, Any]:
        """Validate recovery ownership and attach a display-only saved-record count.

        Interrupted keyword runs may not have a final summary. Count their
        completed records without loading responses; CLI recovery still validates
        every checkpoint before reuse or dispatch.
        """
        from .work_modes import WorkMode, normalize_work_mode
        from gui_qt.workflows.workflow_factory import validate_resume_manifest

        manifest = self.load_manifest_file(manifest_path)
        game_root = self.get_game_root()
        mode = normalize_work_mode(work_mode or WorkMode.BATCH_TRANSLATION)
        validate_resume_manifest(
            mode,
            manifest,
            game_root=str(game_root) if game_root is not None else None,
            normalized_path_text=self._normalized_path_text,
        )
        if mode == WorkMode.SYNC_KEYWORD_EXTRACTION:
            summary = manifest.get('sync_summary')
            if not isinstance(summary, dict) or 'checkpointed_request_count' not in summary:
                completed = Path(manifest_path).parent / 'keyword_checkpoint' / 'completed'
                try:
                    count = sum(1 for path in completed.glob('*.json') if path.is_file())
                except OSError:
                    pass
                else:
                    manifest = {**manifest, '_keyword_saved_request_count': count}
        return manifest

    def _manifest_cache_key(self, path: Path, *, lite: bool) -> str:
        mode = "lite" if lite else "full"
        return f"{self._normalized_path_text(path)}::{mode}"

    def _normalized_path_text(self, path: str | Path) -> str:
        return os.path.normcase(canonical_abs_path(str(path)))

    def _resolve_api_keys_path(self) -> Path:
        """Keys are only read from the tool root; no parent/data fallback."""
        return self.tool_root / "api_keys.json"

    def _path_without_resolve(self, path: str | Path) -> Path:
        candidate = Path(path).expanduser()
        if candidate.is_absolute():
            return candidate
        return candidate.absolute()

    # --- JSON helpers ---

    def _read_json_object(self, path: Path, description: str) -> dict[str, Any]:
        from foundation.config_store import read_json_object
        return read_json_object(path, description)

    def _write_json_object(self, path: Path, data: dict[str, Any]) -> None:
        from foundation.config_store import write_json_object
        write_json_object(path, data)

    # --- Workspace root (multi-project area) ---

    def get_workspace_root(self) -> Path | None:
        """Return the explicit workspace root, or None when unset."""
        return self._workspace_root

    def set_workspace_root(self, path: str | Path) -> Path:
        """Update workspace root and persist it to translator_config.json."""
        p = Path(canonical_abs_path(str(self._path_without_resolve(path))))
        self._save_workspace_root_to_config(p)
        self._workspace_root = p
        return p

    def clear_workspace_root(self) -> None:
        """Clear configured workspace (registry features stay gated until set again)."""
        if not self.config_path.exists():
            self._workspace_root = None
            return
        try:
            data = self._read_json_object(self.config_path, "translator_config.json")
            data.pop("workspace_root", None)
            self._write_json_object(self.config_path, data)
        except Exception:
            # Keep in-memory value if disk write failed (same order as set_workspace_root).
            return
        self._workspace_root = None

    def _load_workspace_root_from_config(self) -> None:
        if not self.config_path.exists():
            return
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8-sig") or "{}")
            raw = data.get("workspace_root")
            if isinstance(raw, str) and raw.strip():
                # Match CLI: expand ~ then canonicalize (absolute/stable path).
                expanded = Path(raw.strip()).expanduser()
                self._workspace_root = Path(canonical_abs_path(str(expanded)))
        except Exception:
            pass

    def _save_workspace_root_to_config(self, workspace_root: Path) -> None:
        data = self._read_json_object(self.config_path, "translator_config.json")
        data["workspace_root"] = canonical_abs_path(str(workspace_root))
        self._write_json_object(self.config_path, data)

    # --- Game root (project directory) ---

    def get_game_root(self) -> Path | None:
        return self._game_root

    def normalize_game_root(self, path: str | Path) -> tuple[Path, bool]:
        """Resolve detected MV packages to content roots, or Ren'Py work layouts."""
        from engine_adapters.project_config import detect_project_material
        original = self._path_without_resolve(path)
        material = detect_project_material(path, self.config_path)
        if material and material['engine'] in {'renpy', 'rpgmaker_mv'}:
            effective = Path(material['content_root'])
            return effective, self._normalized_path_text(original) != self._normalized_path_text(effective)
        if not material and self.load_translator_config().get('engine') in {'rpgmaker_mv', 'sugarcube'}:
            candidate = Path(path).expanduser()
            if not candidate.is_absolute():
                candidate = self.config_path.parent / candidate
            return candidate.resolve(), False
        effective = Path(canonical_abs_path(resolve_effective_game_root(str(original))))
        adjusted = self._normalized_path_text(original) != self._normalized_path_text(effective)
        return effective, adjusted

    def set_game_root(self, path: str | Path) -> tuple[Path, bool]:
        """Update current game root and persist it to translator_config.json."""
        original = self._path_without_resolve(path)
        p, adjusted = self.normalize_game_root(path)
        if not p.exists():
            # Still allow setting even if not exist yet (user may create later)
            pass
        self._save_game_root_to_config(p, selected_root=path)
        self._game_root = p
        if adjusted:
            self._game_root_redirect_from = original
        else:
            self._game_root_redirect_from = None
        return p, adjusted

    def take_game_root_redirect_from(self) -> Path | None:
        """Return and clear the last auto-redirect source path, if any."""
        source = self._game_root_redirect_from
        self._game_root_redirect_from = None
        return source

    def _load_game_root_from_config(self) -> None:
        if not self.config_path.exists():
            return
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8-sig") or "{}")
            game_root = data.get("game_root")
            if isinstance(game_root, str) and game_root.strip():
                original = self._path_without_resolve(game_root)
                effective, adjusted = self.normalize_game_root(game_root)
                self._game_root = effective
                if adjusted:
                    self._game_root_redirect_from = original
                    self._save_game_root_to_config(effective, selected_root=game_root)
        except Exception:
            # Non-fatal for GUI
            pass

    def _save_game_root_to_config(self, game_root: Path, *, selected_root: str | Path | None = None) -> None:
        """Save the effective root and assets, retaining selected layout evidence.

        An empty Ren'Py work copy can be identified by its selected project's
        original/game markers even before preparation populates work/game.
        """
        from engine_adapters.project_config import detect_project_material, resolve_project_configuration
        data = self._read_json_object(self.config_path, "translator_config.json")
        normalized_root = canonical_abs_path(str(game_root))
        previous = resolve_project_configuration(data, self.config_path)
        same_project = self._normalized_path_text(previous.get('game_root') or '') == self._normalized_path_text(normalized_root)
        material = detect_project_material(game_root, self.config_path)
        if material is None and selected_root is not None:
            material = detect_project_material(selected_root, self.config_path)
        previous_material = detect_project_material(data.get('game_root'), self.config_path)
        if (material and material['engine'] == 'rpgmaker_mv' and previous_material
                and previous_material['engine'] == 'rpgmaker_mv'
                and self._normalized_path_text(previous_material['content_root'])
                    == self._normalized_path_text(normalized_root)):
            # Correcting the old explicit Ren'Py default still selects the
            # same MV package. Preserve custom assets and their old anchors.
            same_project = True
            previous = resolve_project_configuration({**data, 'engine': 'rpgmaker_mv'}, self.config_path)
        if material and material['engine'] in {'renpy', 'rpgmaker_mv'}:
            data['engine'] = material['engine']
        if same_project and material and material['engine'] == 'rpgmaker_mv':
            data = previous
        else:
            sync_project_asset_paths_in_config(data, normalized_root)
        if material and material['engine'] in {'renpy', 'rpgmaker_mv'}:
            data['engine'] = material['engine']
        data["game_root"] = normalized_root
        if data.get('engine') == 'rpgmaker_mv' and isinstance(data.get('prepare'), dict):
            data['prepare']['enabled'] = False
        self._write_json_object(self.config_path, data)

    # --- Config helpers (api_keys + translator_config) ---

    def load_api_keys(self) -> list[str]:
        if not self.api_keys_path.exists():
            return []
        try:
            data = json.loads(self.api_keys_path.read_text(encoding="utf-8-sig") or "{}")
            keys = data.get("api_keys", [])
            return [k for k in keys if isinstance(k, str)]
        except Exception:
            return []

    def _is_placeholder_api_key(self, value: str) -> bool:
        text = value.strip().lower()
        if not text:
            return True
        placeholder_markers = (
            "your-key",
            "your api key",
            "your-api-key",
            "your_gemini_api_key",
            "your-gemini-api-key",
            "paste-key",
            "paste-api-key",
            "replace-me",
        )
        return any(marker in text for marker in placeholder_markers)

    def _valid_api_keys(self, keys: list[str]) -> list[str]:
        return [
            key
            for key in keys
            if isinstance(key, str) and key.strip() and not self._is_placeholder_api_key(key)
        ]

    def get_api_key_status(self, *, file_keys: list[str] | None = None) -> tuple[int, str]:
        """Return (valid_count, source).

        Pass ``file_keys`` when the caller already loaded ``api_keys.json`` to
        avoid a second disk read (settings-tab enter hot path).
        """
        loaded_keys = self.load_api_keys() if file_keys is None else file_keys
        valid_file = self._valid_api_keys(loaded_keys)
        if valid_file:
            return len(valid_file), "file"
        env_keys = [
            os.environ.get("GEMINI_API_KEY"),
            os.environ.get("GEMINI_API_KEY_2"),
            os.environ.get("GEMINI_API_KEY_3"),
        ]
        configured_env_keys = self._valid_api_keys([key for key in env_keys if isinstance(key, str)])
        if configured_env_keys:
            return len(configured_env_keys), "environment"
        return 0, ""

    def save_api_keys(self, keys: list[str]) -> None:
        """Save API keys while preserving legacy/unknown fields."""
        data = self._read_json_object(self.api_keys_path, "api_keys.json")
        data["api_keys"] = keys
        self._write_json_object(self.api_keys_path, data)

    def load_legacy_translation_defaults(self) -> LegacyTranslationDefaults:
        """Read inherited translation settings without returning credential fields."""
        try:
            config = self._read_json_object(self.api_keys_path, "api_keys.json")
        except (OSError, ValueError):
            return {}
        return legacy_translation_defaults(config)

    def load_translator_config(self) -> dict[str, Any]:
        if not self.config_path.exists():
            return {}
        try:
            raw = self.config_path.read_text(encoding="utf-8-sig")
            if not raw.strip():
                return {}
            data = json.loads(raw)
            from engine_adapters.project_config import resolve_project_configuration
            if not isinstance(data, dict):
                return {}
            try:
                return resolve_project_configuration(data, self.config_path)
            except ValueError:
                # Keep editable raw fields when an explicit engine value is
                # invalid; opening settings must not discard unrelated keys.
                return data
        except Exception:
            return {}

    def save_translator_config(self, config: dict[str, Any]) -> None:
        """Write config while trying to preserve structure.

        Relative glossary/macro paths are rewritten under the current
        ``game_root`` so a settings save cannot reintroduce tool-directory
        drift for bare names like ``glossary.json``.
        """
        if isinstance(config, dict):
            game_root = str(config.get("game_root") or "").strip()
            if not game_root and self._game_root is not None:
                game_root = str(self._game_root)
            if game_root:
                normalize_relative_project_assets_in_config(config, game_root)
        self._write_json_object(self.config_path, config)
