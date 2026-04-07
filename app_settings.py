# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

"""
Перекрёстные пользовательские настройки приложения (JSON).

Файл: ~/.config/fractalpainter/cv2/settings.json
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

SETTINGS_VERSION = 1
MAX_RECENT_GRAPH_FILES = 10

VALID_UI_THEMES = ("dark", "light", "system")
VALID_UI_LANGUAGES = ("en", "ru")
_COMPUTE_DEVICE_RE = re.compile(r"^(cuda|xpu):\d+$")


def settings_file_path() -> Path:
    return Path.home() / ".config" / "fractalpainter" / "cv2" / "settings.json"


def default_settings() -> Dict[str, Any]:
    return {
        "version": SETTINGS_VERSION,
        "recent_graph_paths": [],
        "ui_theme": "dark",
        "ui_language": "en",
        "compute_device": "auto",
    }


def _merge_defaults(data: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(default_settings())
    out.update(data)
    if not isinstance(out.get("recent_graph_paths"), list):
        out["recent_graph_paths"] = []
    if out.get("ui_theme") not in VALID_UI_THEMES:
        out["ui_theme"] = "dark"
    if out.get("ui_language") not in VALID_UI_LANGUAGES:
        out["ui_language"] = "en"
    cd = str(out.get("compute_device", "auto")).lower().strip()
    if cd not in ("auto", "cpu") and not _COMPUTE_DEVICE_RE.match(cd):
        cd = "auto"
    out["compute_device"] = cd
    # Больше не используются — лимиты undo хранятся в файле графа.
    out.pop("undo_max_steps", None)
    out.pop("undo_max_memory_mb", None)
    return out


def load_settings() -> Dict[str, Any]:
    path = settings_file_path()
    if not path.is_file():
        return default_settings()
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return default_settings()
        return _merge_defaults(data)
    except Exception:
        return default_settings()


def save_settings(data: Dict[str, Any]) -> None:
    path = settings_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    out = dict(data)
    out["version"] = SETTINGS_VERSION
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _normalize_graph_path(path: str) -> str:
    return os.path.normpath(os.path.abspath(os.path.expanduser(str(path).strip())))


def record_recent_graph_path(path: str) -> None:
    p = _normalize_graph_path(path)
    if not p:
        return
    data = load_settings()
    lst = [
        str(x)
        for x in data.get("recent_graph_paths", [])
        if isinstance(x, str) and str(x).strip()
    ]
    lst = [_normalize_graph_path(x) for x in lst]
    lst = [x for x in lst if x != p]
    lst.insert(0, p)
    lst = lst[:MAX_RECENT_GRAPH_FILES]
    data["recent_graph_paths"] = lst
    save_settings(data)


def get_recent_graph_paths() -> List[str]:
    data = load_settings()
    raw = data.get("recent_graph_paths", [])
    if not isinstance(raw, list):
        return []
    out: List[str] = []
    seen: set[str] = set()
    for x in raw:
        if not isinstance(x, str) or not str(x).strip():
            continue
        p = _normalize_graph_path(x)
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
    return out[:MAX_RECENT_GRAPH_FILES]


def clear_recent_graph_paths() -> None:
    data = load_settings()
    data["recent_graph_paths"] = []
    save_settings(data)


def prune_missing_recent_graph_paths() -> None:
    paths = get_recent_graph_paths()
    kept = [p for p in paths if os.path.isfile(p)]
    if kept == paths:
        return
    data = load_settings()
    data["recent_graph_paths"] = kept[:MAX_RECENT_GRAPH_FILES]
    save_settings(data)


def get_ui_theme() -> str:
    t = str(load_settings().get("ui_theme", "dark")).lower().strip()
    if t not in VALID_UI_THEMES:
        return "dark"
    return t


def set_ui_theme(theme: str) -> None:
    theme_l = str(theme).lower().strip()
    if theme_l not in VALID_UI_THEMES:
        return
    data = load_settings()
    data["ui_theme"] = theme_l
    save_settings(data)


def get_ui_language() -> str:
    lng = str(load_settings().get("ui_language", "en")).lower().strip()
    return lng if lng in VALID_UI_LANGUAGES else "en"


def set_ui_language(lang: str) -> None:
    lang_l = str(lang).lower().strip()
    if lang_l not in VALID_UI_LANGUAGES:
        lang_l = "en"
    data = load_settings()
    data["ui_language"] = lang_l
    save_settings(data)


def get_compute_device() -> str:
    cd = str(load_settings().get("compute_device", "auto")).lower().strip()
    if cd in ("auto", "cpu") or _COMPUTE_DEVICE_RE.match(cd):
        return cd
    return "auto"


def set_compute_device(device: str) -> None:
    dv = str(device).lower().strip()
    if dv not in ("auto", "cpu") and not _COMPUTE_DEVICE_RE.match(dv):
        dv = "auto"
    data = load_settings()
    data["compute_device"] = dv
    save_settings(data)
