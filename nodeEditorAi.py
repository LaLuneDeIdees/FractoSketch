# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

"""
Редактор графа узлов (Node): отрисовка в numpy/PIL; главное окно — PySide6 (node_editor_qt).
Использует абстрактный класс nodes.node.Node и готовые узлы из пакета nodes/.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import numpy as np

from app_settings import get_ui_language
from i18n import graph_node_display_title, tr
from nodes.node import Node, ProcessingEngine
from nodes.timer_node import TimerSourceNode
from nodes.hist_render_node import HistRenderNode
from nodes.image_display_node import ImageDisplayNode
from nodes.image_process_node import ImageProcessNode
from nodes.image_merge_node import ImageMergeNode
from nodes.affine_node import AffineTransformNode
from nodes.identity_node import IdentityNode
from nodes.random_router_node import RandomRouterNode
from nodes.math_transform_node import MathTransformNode

from graph_groups_util import ray_exit_rect_center_to_target

# Текстовые заметки на поле графа (мировые координаты, как у узлов).
GRAPH_NOTE_TEXT_MAX = 16000
GRAPH_NOTE_DEFAULT_WIDTH = 200.0
GRAPH_NOTE_WIDTH_MIN = 40.0
GRAPH_NOTE_WIDTH_MAX = 5000.0
# Зона захвата правого края (экран, px) для изменения ширины выделенной заметки.
GRAPH_NOTE_RESIZE_HANDLE_PX = 8.0
# UI-группы узлов (движок графа о них не знает).
GRAPH_GROUP_PAD_GRAPH = 12.0
GRAPH_GROUP_HEADER_GRAPH = 20.0
GRAPH_GROUP_COMPACT_W = 96.0
GRAPH_GROUP_COMPACT_H = 44.0
# Вёрстка текста в координатах графа; на экране масштабируется целиком с zoom (без переноса при зуме).
GRAPH_NOTE_FONT_GRAPH = 13.0
GRAPH_NOTE_PAD_GRAPH = 6.0

# ----- Конфигурация окна -----
WIN_W, WIN_H = 1200, 700
FPS = 60

# Отступы: слева предпросмотр (фракталы / гистограммы), граф, справа параметры.
EDITOR_MARGIN = 48
EDITOR_GAP = 12
PREVIEW_PANEL_W = 320
PARAM_PANEL_W = 320
MIN_PANEL_W = 220
# Минимальные размеры для стартового окна и целевой раскладки (см. compute_layout).
MIN_WIN_W = 900
MIN_WIN_H = 520
SPLITTER_W = 8
# Ниже этих ширин боковые панели не сжимаются (кроме крайнего случая очень узкого окна).
MIN_SIDE_PANEL_W = 32
# Желаемая минимальная ширина средней колонки; при узком окне может быть меньше.
MIN_GRAPH_W = 80


def compute_layout(
    win_w: int,
    win_h: int,
    preview_w: Optional[int] = None,
    params_w: Optional[int] = None,
) -> Tuple[
    Tuple[int, int, int, int], Tuple[int, int, int, int], Tuple[int, int, int, int]
]:
    ww = max(1, int(win_w))
    hh = max(1, int(win_h))
    content_h = max(1, hh - 2 * EDITOR_MARGIN)
    avail_w = max(1, ww - 2 * EDITOR_MARGIN - 2 * EDITOR_GAP)

    pw = int(preview_w) if preview_w is not None else PREVIEW_PANEL_W
    qw = int(params_w) if params_w is not None else PARAM_PANEL_W
    pw = max(MIN_SIDE_PANEL_W, min(pw, max(MIN_SIDE_PANEL_W, avail_w - 2)))
    qw = max(MIN_SIDE_PANEL_W, min(qw, max(MIN_SIDE_PANEL_W, avail_w - pw - 1)))
    graph_w = avail_w - pw - qw

    max_graph = max(1, avail_w - 2 * MIN_SIDE_PANEL_W)
    target_graph = min(MIN_GRAPH_W, max_graph)
    while graph_w < target_graph:
        shrunk = False
        if pw > MIN_SIDE_PANEL_W and pw >= qw:
            pw -= 1
            shrunk = True
        elif qw > MIN_SIDE_PANEL_W:
            qw -= 1
            shrunk = True
        if not shrunk:
            break
        graph_w = avail_w - pw - qw

    graph_w = max(1, avail_w - pw - qw)
    pw = max(1, min(pw, avail_w - 2))
    qw = max(1, min(qw, avail_w - pw - 1))
    graph_w = avail_w - pw - qw
    pw, qw, graph_w = int(pw), int(qw), int(graph_w)

    preview_vp = (EDITOR_MARGIN, EDITOR_MARGIN, pw, content_h)
    graph_vp = (EDITOR_MARGIN + pw + EDITOR_GAP, EDITOR_MARGIN, graph_w, content_h)
    params_vp = (
        EDITOR_MARGIN + pw + EDITOR_GAP + graph_w + EDITOR_GAP,
        EDITOR_MARGIN,
        qw,
        content_h,
    )
    return preview_vp, graph_vp, params_vp

# Предпросмотр: равный масштаб по осям, по умолчанию Y∈[-1,1] и X согласован с пропорциями панели (fractal_preview)
DEFAULT_PREVIEW_VIEWPORT, DEFAULT_VIEWPORT, DEFAULT_PARAMS_VIEWPORT = compute_layout(
    WIN_W, WIN_H
)


@dataclass
class UndoScope:
    """Область снимка для undo: полный граф или только перечисленные узлы/рёбра/заметки."""

    full: bool = True
    node_ids: Optional[Set[str]] = None
    edges_full: bool = False
    notes_full: bool = False
    groups_full: bool = False
    view_full: bool = False
    positions_only: bool = False
    positions_note_ids: Optional[Set[str]] = None


@dataclass
class EditorFontConfig:
    """Шрифт PIL для подписей узлов и подсказок (None — встроенный по умолчанию)."""

    path: Optional[str] = None
    size: int = 13


def _load_pil_font(cfg: EditorFontConfig):
    from PIL import ImageFont

    if cfg.path:
        try:
            return ImageFont.truetype(cfg.path, cfg.size)
        except OSError:
            pass
    for fallback in ("DejaVuSans.ttf", "arial.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(fallback, cfg.size)
        except OSError:
            continue
    return ImageFont.load_default()

NODE_MIN_W = 168
NODE_HEADER_H = 22
PORT_ROW_H = 18
PORT_RADIUS = 7


def _node_body_height(node: Node) -> int:
    n_in = max(len(node.input_ports), 1)
    n_out = max(len(node.output_ports), 1)
    rows = max(n_in, n_out)
    return NODE_HEADER_H + 8 + rows * PORT_ROW_H + 8


def _node_size(node: Node) -> Tuple[int, int]:
    w = NODE_MIN_W
    h = _node_body_height(node)
    return w, h


def draw_numpy_with_pil(img: np.ndarray, draw_fn) -> None:
    """
    Рисует поверх буфера через PIL.

    Буфер в формате pygame: shape (W, H, 3), индексация [x, y].
    PIL / Image.fromarray ожидают (H, W, 3), строка = y, столбец = x — поэтому транспонирование.
    """
    from PIL import Image, ImageDraw

    pil = Image.fromarray(np.transpose(img, (1, 0, 2)))
    dr = ImageDraw.Draw(pil)
    draw_fn(dr, pil)
    img[:, :, :] = np.transpose(np.asarray(pil), (1, 0, 2))


class NodeGraphEditor:
    """
    Визуальный редактор: позиции узлов, соединения через Node.connect,
    фоновый ProcessingEngine для process().

    Позиции узлов — в координатах графа (мир). В окне просмотра: экран = граф * zoom + pan,
    где (sx, sy) — локальные координаты внутри прямоугольника viewport.
    """

    ZOOM_MIN = 0.08
    ZOOM_MAX = 8.0
    ZOOM_STEP = 1.12

    def __init__(
        self,
        viewport: Tuple[int, int, int, int] = DEFAULT_VIEWPORT,
        font: Optional[EditorFontConfig] = None,
    ) -> None:
        self.vp_x, self.vp_y, self.view_w, self.view_h = viewport
        if self.view_w < 32 or self.view_h < 32:
            raise ValueError("viewport width/height must be at least 32")
        self.font_config = font or EditorFontConfig()
        self._pil_font = _load_pil_font(self.font_config)
        self._font_scaled: Any = self._pil_font
        self._font_scaled_size: int = self.font_config.size

        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._panning = False
        self._pan_last: Optional[Tuple[float, float]] = None

        self.engine = ProcessingEngine()
        self.positions: Dict[str, Tuple[float, float]] = {}
        self.selected_ids: Set[str] = set()
        self.selected_id: Optional[str] = None  # для UI: только если ровно один выбран
        self.dragging_id: Optional[str] = None
        self.drag_offset: Tuple[float, float] = (0.0, 0.0)
        self._drag_grab_graph: Optional[Tuple[float, float]] = None
        self._drag_origins: Optional[Dict[str, Tuple[float, float]]] = None
        self.marquee_active: bool = False
        self.marquee_x0: float = 0.0
        self.marquee_y0: float = 0.0
        self.marquee_x1: float = 0.0
        self.marquee_y1: float = 0.0
        self.marquee_additive: bool = False
        self.wire_from: Optional[Tuple[Node, str]] = None
        self.mouse: Tuple[int, int] = (0, 0)
        self.lock = threading.Lock()
        # Дочерний ProcessingEngine (multiprocessing); UI держит зеркальный граф на главном процессе.
        self.engine_subprocess: Any = None
        self._worker_graph_dirty = False
        self._render_cache_qpixmap: Any = None
        self._render_cache_sig: Optional[Tuple[Any, ...]] = None
        self._clipboard_graph: Optional[Dict[str, Any]] = None
        self.selected_connections: Set[Tuple[str, str, str, str]] = set()
        # Палитра области графа: "dark" | "light" (синхронизируется с темой приложения в Qt UI).
        self._graph_palette: str = "dark"
        # Фон панели предпросмотра (RGB 0..255); хранится в JSON графа, по умолчанию чёрный.
        self.preview_background_rgb: Tuple[int, int, int] = (0, 0, 0)
        # Путь текущего JSON на диске (после открытия/сохранения); для быстрого Save.
        self.graph_document_path: Optional[str] = None
        # Undo/redo: снимки и лимиты хранятся в файле графа (по умолчанию без ограничений).
        self._undo_stack: Deque[Dict[str, Any]] = deque()
        self._redo_stack: Deque[Dict[str, Any]] = deque()
        self._undo_stack_sizes: Deque[int] = deque()
        self._undo_max_steps: int = 0
        self._undo_max_memory_mb: float = 0.0
        self._history_batch_depth: int = 0
        self._history_batch_snapshot: Optional[Dict[str, Any]] = None
        self._history_restoring: bool = False
        self.graph_notes: List[Dict[str, Any]] = []
        self.selected_note_ids: Set[str] = set()
        self.dragging_note_id: Optional[str] = None
        self._drag_note_grab_graph: Optional[Tuple[float, float]] = None
        self._drag_note_origins: Optional[Dict[str, Tuple[float, float]]] = None
        self.resizing_note_id: Optional[str] = None
        self._resize_note_start_mx: float = 0.0
        self._resize_note_start_width: float = GRAPH_NOTE_DEFAULT_WIDTH
        self.graph_groups: List[Dict[str, Any]] = []
        self.selected_group_ids: Set[str] = set()
        self.dragging_group_id: Optional[str] = None
        self._drag_group_grab_graph: Optional[Tuple[float, float]] = None
        self._drag_group_origins: Optional[Dict[str, Tuple[float, float]]] = None
        self._drag_group_compact0: Optional[Tuple[float, float]] = None
        self._drag_group_note_origins: Optional[Dict[str, Tuple[float, float]]] = None

    @staticmethod
    def _measure_snapshot_bytes(st: Dict[str, Any]) -> int:
        """Оценка размера снимка (как сериализованный JSON) для лимита по памяти."""
        try:
            return len(
                json.dumps(
                    st,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    default=str,
                )
            )
        except Exception:
            return 1024

    @staticmethod
    def _history_fingerprint_from_payload(
        graph: Dict[str, Any],
        graph_document_path: Any,
        selected_ids: List[str],
        selected_id: Optional[str],
        selected_note_ids: List[str],
        selected_group_ids: List[str],
    ) -> int:
        """Компактный отпечаток состояния для сравнения снимков без рекурсивного == по всему графу."""
        blob = json.dumps(
            {
                "g": graph,
                "p": graph_document_path,
                "si": sorted(selected_ids),
                "sid": selected_id,
                "sn": sorted(selected_note_ids),
                "sg": sorted(selected_group_ids),
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            default=str,
        ).encode("utf-8")
        return int.from_bytes(
            hashlib.blake2b(blob, digest_size=8).digest(), "little"
        )

    def _trim_undo_stack(self, max_steps: int, max_bytes: int) -> None:
        if max_bytes > 0:
            if len(self._undo_stack_sizes) != len(self._undo_stack):
                self._undo_stack_sizes = deque(
                    self._measure_snapshot_bytes(s) for s in self._undo_stack
                )
            elif len(self._undo_stack) > 0 and all(
                s == 0 for s in self._undo_stack_sizes
            ):
                self._undo_stack_sizes = deque(
                    self._measure_snapshot_bytes(s) for s in self._undo_stack
                )
        if max_steps > 0:
            while len(self._undo_stack) > max_steps:
                self._undo_stack.popleft()
                self._undo_stack_sizes.popleft()
        if max_bytes > 0:
            total = sum(self._undo_stack_sizes)
            while len(self._undo_stack) > 0 and total > max_bytes:
                total -= self._undo_stack_sizes[0]
                self._undo_stack.popleft()
                self._undo_stack_sizes.popleft()

    def get_undo_history_limits(self) -> Tuple[int, int]:
        """(max_steps, max_total_bytes). Ноль в любом смысле — без лимита по этой оси."""
        ms = max(0, int(self._undo_max_steps))
        mm = max(0.0, float(self._undo_max_memory_mb))
        max_bytes = 0 if mm <= 0 else int(mm * 1024 * 1024)
        return ms, max_bytes

    def get_undo_max_steps(self) -> int:
        return int(self._undo_max_steps)

    def get_undo_max_memory_mb(self) -> float:
        return float(self._undo_max_memory_mb)

    def set_undo_limits(self, max_steps: int, max_memory_mb: float) -> None:
        try:
            ms = int(max_steps)
        except (TypeError, ValueError):
            ms = 0
        self._undo_max_steps = max(0, min(ms, 10_000_000))
        try:
            mm = float(max_memory_mb)
        except (TypeError, ValueError):
            mm = 0.0
        self._undo_max_memory_mb = max(0.0, min(mm, 262144.0))

    def clear_history_session(self) -> None:
        """Пустая история и лимиты по умолчанию (без ограничений)."""
        self.set_undo_limits(0, 0.0)
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._undo_stack_sizes.clear()

    def export_history_session(self) -> Dict[str, Any]:
        return {
            "undo_limits": {
                "max_steps": int(self._undo_max_steps),
                "max_memory_mb": float(self._undo_max_memory_mb),
            },
            "undo": list(self._undo_stack),
            "redo": list(self._redo_stack),
        }

    def restore_history_session(self, session: Optional[Dict[str, Any]]) -> None:
        """Восстановить стеки и лимиты из payload файла (или сброс при None / не dict)."""
        if not isinstance(session, dict):
            self.clear_history_session()
            return
        lim = session.get("undo_limits") or {}
        try:
            ms = int(lim.get("max_steps", 0))
        except (TypeError, ValueError):
            ms = 0
        try:
            mm = float(lim.get("max_memory_mb", 0))
        except (TypeError, ValueError):
            mm = 0.0
        self.set_undo_limits(ms, mm)
        undo_raw = session.get("undo")
        redo_raw = session.get("redo")
        self._undo_stack = deque(d for d in (undo_raw or []) if isinstance(d, dict))
        self._redo_stack = deque(d for d in (redo_raw or []) if isinstance(d, dict))
        self._rebuild_undo_stack_sizes()
        msb, mbb = self.get_undo_history_limits()
        self._trim_undo_stack(msb, mbb)

    def _rebuild_undo_stack_sizes(self) -> None:
        _, mb = self.get_undo_history_limits()
        self._undo_stack_sizes = deque(
            (self._measure_snapshot_bytes(s) if mb > 0 else 0) for s in self._undo_stack
        )

    def _append_undo_state(self, st: Dict[str, Any]) -> None:
        ms, mb = self.get_undo_history_limits()
        self._undo_stack.append(st)
        self._undo_stack_sizes.append(self._measure_snapshot_bytes(st) if mb > 0 else 0)
        self._trim_undo_stack(ms, mb)

    def trim_undo_to_current_settings(self) -> None:
        """Применить текущие лимиты к уже накопленному стеку (после смены настроек)."""
        ms, mb = self.get_undo_history_limits()
        self._trim_undo_stack(ms, mb)

    def set_graph_palette(self, palette: str) -> None:
        """Светлая/тёмная отрисовка редактора графа (независимо от Qt-стиля вне этой панели)."""
        p = str(palette).lower().strip()
        p = "light" if p == "light" else "dark"
        if self._graph_palette == p:
            return
        self._graph_palette = p
        self._render_cache_sig = None

    def _graph_theme_colors(self) -> Dict[str, Tuple[int, int, int]]:
        if self._graph_palette == "light":
            return {
                "bg": (240, 241, 245),
                "node": (218, 220, 230),
                "node_hi": (198, 210, 235),
                "hdr": (208, 211, 222),
                "border": (130, 135, 152),
                "in_port": (40, 110, 210),
                "in_ring": (25, 80, 160),
                "out_port": (210, 110, 35),
                "out_ring": (160, 75, 25),
                "wire": (85, 90, 105),
                "wire_sel": (220, 150, 35),
                "text": (28, 30, 38),
                "help": (95, 100, 115),
                "wire_preview": (95, 88, 82),
                "marquee": (70, 115, 200),
                "note_bg": (255, 252, 220),
                "note_border": (190, 180, 130),
                "note_sel_border": (80, 120, 200),
                "group_fill": (190, 210, 240),
                "group_frame": (100, 130, 175),
                "group_hdr": (210, 215, 228),
            }
        return {
            "bg": (42, 44, 52),
            "node": (68, 72, 88),
            "node_hi": (88, 96, 120),
            "hdr": (52, 56, 70),
            "border": (120, 128, 150),
            "in_port": (90, 170, 255),
            "in_ring": (40, 90, 140),
            "out_port": (255, 170, 90),
            "out_ring": (140, 90, 40),
            "wire": (160, 175, 200),
            "wire_sel": (255, 220, 100),
            "text": (230, 232, 240),
            "help": (160, 165, 180),
            "wire_preview": (230, 210, 200),
            "marquee": (130, 160, 220),
            "note_bg": (88, 84, 58),
            "note_border": (140, 135, 100),
            "note_sel_border": (255, 220, 120),
            "group_fill": (80, 110, 160),
            "group_frame": (130, 155, 200),
            "group_hdr": (60, 65, 78),
        }

    def graph_to_screen(self, gx: float, gy: float) -> Tuple[float, float]:
        return gx * self.zoom + self.pan_x, gy * self.zoom + self.pan_y

    def screen_to_graph(self, sx: float, sy: float) -> Tuple[float, float]:
        return (sx - self.pan_x) / self.zoom, (sy - self.pan_y) / self.zoom

    def zoom_at_screen_point(self, sx: float, sy: float, factor: float) -> None:
        """Масштабирование к точке (sx, sy) в локальных координатах viewport."""
        gx = (sx - self.pan_x) / self.zoom
        gy = (sy - self.pan_y) / self.zoom
        new_zoom = float(np.clip(self.zoom * factor, self.ZOOM_MIN, self.ZOOM_MAX))
        self.zoom = new_zoom
        self.pan_x = sx - gx * self.zoom
        self.pan_y = sy - gy * self.zoom

    def _ensure_scaled_font(self) -> Any:
        fs = int(max(6, min(40, round(self.font_config.size * self.zoom))))
        if fs != self._font_scaled_size:
            self._font_scaled_size = fs
            from PIL import ImageFont

            if self.font_config.path:
                try:
                    self._font_scaled = ImageFont.truetype(self.font_config.path, fs)
                except OSError:
                    self._font_scaled = _load_pil_font(
                        EditorFontConfig(path=None, size=fs)
                    )
            else:
                self._font_scaled = _load_pil_font(EditorFontConfig(path=None, size=fs))
        return self._font_scaled

    def global_to_local(self, sx: float, sy: float) -> Tuple[float, float]:
        return sx - self.vp_x, sy - self.vp_y

    def contains_screen(self, screen_pos: Tuple[int, int]) -> bool:
        sx, sy = screen_pos
        return (
            self.vp_x <= sx < self.vp_x + self.view_w
            and self.vp_y <= sy < self.vp_y + self.view_h
        )

    def _by_id(self, nid: str) -> Optional[Node]:
        for n in self.engine.nodes:
            if n.id == nid:
                return n
        return None

    @staticmethod
    def _history_state_equal(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
        fa, fb = a.get("_fp"), b.get("_fp")
        if fa is not None and fb is not None:
            return bool(fa == fb)
        return a == b

    @staticmethod
    def _snapshot_fingerprint_unified(snap: Dict[str, Any]) -> int:
        keys = {k: v for k, v in snap.items() if k != "_fp"}
        blob = json.dumps(
            keys,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            default=str,
        ).encode("utf-8")
        return int.from_bytes(
            hashlib.blake2b(blob, digest_size=8).digest(), "little"
        )

    @staticmethod
    def _undo_scope_for_mirror(prev: Dict[str, Any]) -> UndoScope:
        if prev.get("kind") != "partial":
            return UndoScope(full=True)
        if prev.get("pos_only"):
            pos = prev.get("positions") or {}
            ids = {str(k) for k in pos} if isinstance(pos, dict) else set()
            npos = prev.get("note_positions") or {}
            nids = (
                {str(k) for k in npos}
                if isinstance(npos, dict) and npos
                else None
            )
            return UndoScope(
                full=False,
                node_ids=ids,
                positions_only=True,
                positions_note_ids=nids,
            )
        nodes = prev.get("nodes") or {}
        ids = {str(k) for k in nodes} if isinstance(nodes, dict) else set()
        return UndoScope(
            full=False,
            node_ids=ids,
            edges_full=prev.get("edges") is not None,
            notes_full=prev.get("notes") is not None,
            groups_full=prev.get("groups") is not None,
            view_full=prev.get("view") is not None,
        )

    def _capture_full_history_state(self) -> Dict[str, Any]:
        from graph_io import export_graph_dict

        data = export_graph_dict(self)
        sid = list(self.selected_ids)
        snid = list(self.selected_note_ids)
        sgid = list(self.selected_group_ids)
        path = self.graph_document_path
        return {
            "graph": data,
            "selected_ids": sid,
            "selected_id": self.selected_id,
            "selected_note_ids": snid,
            "selected_group_ids": sgid,
            "graph_document_path": path,
        }

    def _capture_positions_only(self, sc: UndoScope) -> Dict[str, Any]:
        sid = list(self.selected_ids)
        snid = list(self.selected_note_ids)
        sgid = list(self.selected_group_ids)
        path = self.graph_document_path
        pos: Dict[str, List[float]] = {}
        with self.lock:
            for nid in sc.node_ids or []:
                if nid in self.positions:
                    x, y = self.positions[nid]
                    pos[str(nid)] = [float(x), float(y)]
        note_pos: Dict[str, List[float]] = {}
        if sc.positions_note_ids:
            pmap = self._graph_note_positions_map()
            for nid in sc.positions_note_ids:
                if str(nid) in pmap:
                    x, y = pmap[str(nid)]
                    note_pos[str(nid)] = [float(x), float(y)]
        out: Dict[str, Any] = {
            "kind": "partial",
            "pos_only": True,
            "positions": pos,
            "selected_ids": sid,
            "selected_id": self.selected_id,
            "selected_note_ids": snid,
            "selected_group_ids": sgid,
            "graph_document_path": path,
        }
        if note_pos:
            out["note_positions"] = note_pos
        return out

    def _capture_partial_history_state(self, sc: UndoScope) -> Dict[str, Any]:
        from graph_io import export_edges_list, export_node_record

        sid = list(self.selected_ids)
        snid = list(self.selected_note_ids)
        sgid = list(self.selected_group_ids)
        path = self.graph_document_path
        nodes_out: Dict[str, Any] = {}
        ids = sc.node_ids or set()
        for nid in sorted(ids, key=str):
            n = self._by_id(str(nid))
            if n is None:
                nodes_out[str(nid)] = None
            else:
                nodes_out[str(nid)] = export_node_record(self, n)
        positions: Dict[str, List[float]] = {}
        with self.lock:
            for nid in ids:
                if str(nid) in self.positions:
                    x, y = self.positions[str(nid)]
                    positions[str(nid)] = [float(x), float(y)]
        edges = export_edges_list(self) if sc.edges_full else None
        notes = copy.deepcopy(self.graph_notes) if sc.notes_full else None
        groups = copy.deepcopy(self.graph_groups) if sc.groups_full else None
        view = None
        if sc.view_full:
            view = {
                "zoom": float(self.zoom),
                "pan_x": float(self.pan_x),
                "pan_y": float(self.pan_y),
            }
        return {
            "kind": "partial",
            "pos_only": False,
            "nodes": nodes_out,
            "positions": positions,
            "edges": edges,
            "notes": notes,
            "groups": groups,
            "view": view,
            "selected_ids": sid,
            "selected_id": self.selected_id,
            "selected_note_ids": snid,
            "selected_group_ids": sgid,
            "graph_document_path": path,
        }

    def _capture_history_state(self, scope: Optional[UndoScope] = None) -> Dict[str, Any]:
        sc = scope if scope is not None else UndoScope(full=True)
        if sc.full:
            snap = self._capture_full_history_state()
        elif sc.positions_only and (sc.node_ids or sc.positions_note_ids):
            snap = self._capture_positions_only(sc)
        else:
            snap = self._capture_partial_history_state(sc)
        snap["_fp"] = self._snapshot_fingerprint_unified(snap)
        return snap

    def _restore_history_state(self, st: Dict[str, Any]) -> None:
        from graph_io import import_graph_dict, restore_partial_history_state

        self._history_restoring = True
        try:
            if st.get("kind") == "partial":
                restore_partial_history_state(self, st)
            else:
                import_graph_dict(self, st.get("graph", {}), apply_session=False)
                self.graph_document_path = st.get("graph_document_path")
                valid_ids = {n.id for n in self.engine.nodes}
                selected = {nid for nid in st.get("selected_ids", []) if nid in valid_ids}
                self.selected_ids = selected
                sid = st.get("selected_id")
                self.selected_id = (
                    sid if isinstance(sid, str) and sid in valid_ids else None
                )
                self._sync_selected_id()
                valid_notes = {
                    str(n.get("id", "")) for n in self.graph_notes if n.get("id")
                }
                sn = st.get("selected_note_ids", [])
                if isinstance(sn, list):
                    self.selected_note_ids = {
                        str(x) for x in sn if isinstance(x, str) and x in valid_notes
                    }
                else:
                    self.selected_note_ids = set()
                valid_g = {
                    str(g.get("id", "")) for g in self.graph_groups if g.get("id")
                }
                sg = st.get("selected_group_ids", [])
                if isinstance(sg, list):
                    self.selected_group_ids = {
                        str(x) for x in sg if isinstance(x, str) and x in valid_g
                    }
                else:
                    self.selected_group_ids = set()
            self.mark_worker_graph_dirty()
        finally:
            self._history_restoring = False

    def _checkpoint_before_mutation(self, scope: Optional[UndoScope] = None) -> None:
        if self._history_restoring:
            return
        eff = scope if scope is not None else UndoScope(full=True)
        if self._history_batch_depth > 0:
            if self._history_batch_snapshot is None:
                self._history_batch_snapshot = self._capture_history_state(
                    UndoScope(full=True)
                )
            return
        cur = self._capture_history_state(eff)
        if self._undo_stack and self._history_state_equal(self._undo_stack[-1], cur):
            return
        self._append_undo_state(cur)
        self._redo_stack.clear()

    def history_begin_batch(self) -> None:
        if self._history_restoring:
            return
        self._history_batch_depth += 1

    def history_end_batch(self) -> None:
        if self._history_restoring:
            return
        if self._history_batch_depth <= 0:
            self._history_batch_depth = 0
            return
        self._history_batch_depth -= 1
        if self._history_batch_depth > 0:
            return
        snap = self._history_batch_snapshot
        self._history_batch_snapshot = None
        if snap is None:
            return
        cur = self._capture_history_state(self._undo_scope_for_mirror(snap))
        if self._history_state_equal(snap, cur):
            return
        if self._undo_stack and self._history_state_equal(self._undo_stack[-1], snap):
            return
        self._append_undo_state(snap)
        self._redo_stack.clear()

    def history_undo(self) -> bool:
        if self._history_restoring or not self._undo_stack:
            return False
        prev = self._undo_stack.pop()
        self._undo_stack_sizes.pop()
        cur = self._capture_history_state(self._undo_scope_for_mirror(prev))
        self._redo_stack.append(cur)
        self._restore_history_state(prev)
        return True

    def history_redo(self) -> bool:
        if self._history_restoring or not self._redo_stack:
            return False
        nxt = self._redo_stack.pop()
        cur = self._capture_history_state(self._undo_scope_for_mirror(nxt))
        self._append_undo_state(cur)
        self._restore_history_state(nxt)
        return True

    def add_node(
        self, node: Node, x: float, y: float, *, record_undo: bool = True
    ) -> None:
        if record_undo:
            self._checkpoint_before_mutation(
                UndoScope(
                    full=False,
                    node_ids={str(node.id)},
                    edges_full=False,
                    notes_full=False,
                    groups_full=False,
                    view_full=False,
                )
            )
        with self.lock:
            self.engine.add_node(node)
            self.positions[node.id] = (float(x), float(y))
        if self.engine_subprocess is not None and isinstance(node, TimerSourceNode):
            node.set_ui_mirror_mode(True)
        self.mark_worker_graph_dirty()

    def _purge_node(self, node: Node) -> None:
        if isinstance(node, TimerSourceNode):
            node.stop()
        with self.lock:
            for n in self.engine.nodes:
                if n is node:
                    continue
                for port in n.output_ports:
                    conns = n.output_connections[port]
                    n.output_connections[port] = [
                        (t, tp) for t, tp in conns if t is not node
                    ]
            if node in self.engine.nodes:
                self.engine.nodes.remove(node)
            self.positions.pop(node.id, None)
            self.selected_ids.discard(node.id)
            self.selected_connections = {
                c for c in self.selected_connections if c[0] != node.id and c[2] != node.id
            }
            self._sync_selected_id()
            if self.dragging_id == node.id:
                self.dragging_id = None
                self._drag_grab_graph = None
                self._drag_origins = None
        self._prune_groups_for_removed_node(node.id)
        self.mark_worker_graph_dirty()

    def set_viewport(self, viewport: Tuple[int, int, int, int]) -> None:
        vx, vy, vw, vh = viewport
        self.vp_x = int(vx)
        self.vp_y = int(vy)
        self.view_w = max(1, int(vw))
        self.view_h = max(1, int(vh))

    def _sync_selected_id(self) -> None:
        if len(self.selected_ids) == 1:
            self.selected_id = next(iter(self.selected_ids))
        else:
            self.selected_id = None

    def attach_engine_subprocess(self, worker: Any) -> None:
        """Запуск вычислений графа в отдельном процессе; синхронизация через export/import_graph_dict."""
        self.engine_subprocess = worker
        for n in list(self.engine.nodes):
            if isinstance(n, TimerSourceNode):
                n.set_ui_mirror_mode(True)
        self.mark_worker_graph_dirty()

    def mark_worker_graph_dirty(self) -> None:
        if self.engine_subprocess is not None:
            self._worker_graph_dirty = True

    def flush_worker_graph(self) -> None:
        if self.engine_subprocess is None or not self._worker_graph_dirty:
            return
        self._worker_graph_dirty = False
        from graph_io import export_graph_dict

        self.engine_subprocess.sync_graph(export_graph_dict(self))

    def remove_node(self, node: Node) -> None:
        self._checkpoint_before_mutation(
            UndoScope(
                full=False,
                node_ids={node.id},
                edges_full=True,
                groups_full=True,
            )
        )
        self._purge_node(node)

    def _collapsed_node_ids(self) -> Set[str]:
        out: Set[str] = set()
        for g in self.graph_groups:
            if not g.get("collapsed"):
                continue
            for nid in g.get("node_ids", []):
                out.add(str(nid))
        return out

    def _group_by_id(self, gid: str) -> Optional[Dict[str, Any]]:
        for g in self.graph_groups:
            if str(g.get("id", "")) == gid:
                return g
        return None

    def _graph_note_dict(self, nid: str) -> Optional[Dict[str, Any]]:
        for n in self.graph_notes:
            if str(n.get("id", "")) == str(nid):
                return n
        return None

    def _collapsed_note_ids(self) -> Set[str]:
        out: Set[str] = set()
        for g in self.graph_groups:
            if not g.get("collapsed"):
                continue
            for x in g.get("note_ids", []):
                out.add(str(x))
        return out

    def _expanded_union_node_ids(self) -> Set[str]:
        s: Set[str] = set()
        for g in self.graph_groups:
            if g.get("collapsed"):
                continue
            for x in g.get("node_ids", []):
                s.add(str(x))
        return s

    def _expanded_union_note_ids(self) -> Set[str]:
        s: Set[str] = set()
        for g in self.graph_groups:
            if g.get("collapsed"):
                continue
            for x in g.get("note_ids", []):
                s.add(str(x))
        return s

    def _nodes_z_order_bottom_to_top(self, nodes_list: List[Node]) -> List[Node]:
        collapsed = self._collapsed_node_ids()
        exp_set = self._expanded_union_node_ids()
        external: List[Node] = []
        for n in nodes_list:
            if n.id in collapsed:
                continue
            if n.id not in exp_set:
                external.append(n)
        out: List[Node] = []
        out.extend(external)
        for g in self.graph_groups:
            if g.get("collapsed"):
                continue
            mids = {str(x) for x in g.get("node_ids", [])}
            if not mids:
                continue
            for n in nodes_list:
                if n.id in collapsed:
                    continue
                if n.id in mids:
                    out.append(n)
        return out

    def _notes_z_order_bottom_to_top(self) -> List[Dict[str, Any]]:
        cnotes = self._collapsed_note_ids()
        exp_set = self._expanded_union_note_ids()
        external: List[Dict[str, Any]] = []
        for note in self.graph_notes:
            nid = str(note.get("id", ""))
            if nid in cnotes:
                continue
            if nid not in exp_set:
                external.append(note)
        out: List[Dict[str, Any]] = []
        out.extend(external)
        for g in self.graph_groups:
            if g.get("collapsed"):
                continue
            mids = {str(x) for x in g.get("note_ids", [])}
            if not mids:
                continue
            for note in self.graph_notes:
                nid = str(note.get("id", ""))
                if nid in cnotes:
                    continue
                if nid in mids:
                    out.append(note)
        return out

    def _group_compact_screen_rect(self, g: Dict[str, Any]) -> Tuple[float, float, float, float]:
        x = float(g.get("compact_x", 0.0))
        y = float(g.get("compact_y", 0.0))
        sx0, sy0 = self.graph_to_screen(x, y)
        z = self.zoom
        return sx0, sy0, GRAPH_GROUP_COMPACT_W * z, GRAPH_GROUP_COMPACT_H * z

    def _group_content_bbox_graph(
        self, g: Dict[str, Any]
    ) -> Optional[Tuple[float, float, float, float]]:
        xs0: Optional[float] = None
        ys0: Optional[float] = None
        x1: Optional[float] = None
        y1: Optional[float] = None
        for nid in g.get("node_ids", []):
            node = self._by_id(str(nid))
            if not node or node.id not in self.positions:
                continue
            a, b, c, d = self.node_rect(node)
            x0_, y0_, x1_, y1_ = min(a, c), min(b, d), max(a, c), max(b, d)
            if xs0 is None:
                xs0, ys0, x1, y1 = x0_, y0_, x1_, y1_
            else:
                xs0 = min(xs0, x0_)
                ys0 = min(ys0, y0_)
                x1 = max(x1, x1_)
                y1 = max(y1, y1_)
        for ntid in g.get("note_ids", []):
            note = self._graph_note_dict(str(ntid))
            if not note:
                continue
            nx = float(note.get("x", 0.0))
            ny = float(note.get("y", 0.0))
            w_g, _iw, _hi, h_tot = self._note_layout_graph(note)
            x0_, y0_, x1_, y1_ = nx, ny, nx + w_g, ny + h_tot
            if xs0 is None:
                xs0, ys0, x1, y1 = x0_, y0_, x1_, y1_
            else:
                xs0 = min(xs0, x0_)
                ys0 = min(ys0, y0_)
                x1 = max(x1, x1_)
                y1 = max(y1, y1_)
        if xs0 is None or x1 is None or ys0 is None or y1 is None:
            return None
        return xs0, ys0, x1, y1

    def _group_expanded_frame_graph(
        self, g: Dict[str, Any]
    ) -> Optional[Tuple[float, float, float, float]]:
        bb = self._group_content_bbox_graph(g)
        if bb is None:
            return None
        x0, y0, x1, y1 = bb
        p = GRAPH_GROUP_PAD_GRAPH
        h = GRAPH_GROUP_HEADER_GRAPH
        return x0 - p, y0 - p - h, x1 + p, y1 + p

    def _group_title_strip_graph(
        self, g: Dict[str, Any]
    ) -> Optional[Tuple[float, float, float, float]]:
        fr = self._group_expanded_frame_graph(g)
        if fr is None:
            return None
        fx0, fy0, fx1, fy1 = fr
        hh = GRAPH_GROUP_HEADER_GRAPH
        return fx0, fy0, fx1, fy0 + hh

    def hit_test_group(self, mx: float, my: float) -> Optional[str]:
        gx, gy = self.screen_to_graph(mx, my)
        for g in reversed(self.graph_groups):
            gid = str(g.get("id", ""))
            if not gid:
                continue
            if g.get("collapsed"):
                cx = float(g.get("compact_x", 0.0))
                cy = float(g.get("compact_y", 0.0))
                if (
                    cx <= gx <= cx + GRAPH_GROUP_COMPACT_W
                    and cy <= gy <= cy + GRAPH_GROUP_COMPACT_H
                ):
                    return gid
            else:
                ts = self._group_title_strip_graph(g)
                if ts is None:
                    continue
                tx0, ty0, tx1, ty1 = ts
                if tx0 <= gx <= tx1 and ty0 <= gy <= ty1:
                    return gid
        return None

    def _prune_groups_for_removed_node(self, nid: str) -> None:
        for g in self.graph_groups:
            g["node_ids"] = [str(x) for x in g.get("node_ids", []) if str(x) != nid]
        self._prune_empty_groups()

    def _prune_groups_for_removed_note(self, note_id: str) -> None:
        for g in self.graph_groups:
            g["note_ids"] = [str(x) for x in g.get("note_ids", []) if str(x) != str(note_id)]
        self._prune_empty_groups()

    def _prune_empty_groups(self) -> None:
        dead = {
            str(g.get("id", ""))
            for g in self.graph_groups
            if len(g.get("node_ids", [])) < 1 and len(g.get("note_ids", [])) < 1
        }
        self.graph_groups = [
            g
            for g in self.graph_groups
            if len(g.get("node_ids", [])) > 0 or len(g.get("note_ids", [])) > 0
        ]
        self.selected_group_ids -= dead

    def create_graph_group_from_selection(self, title: Optional[str] = None) -> Optional[str]:
        ids = [nid for nid in self.selected_ids if self._by_id(nid)]
        note_ids_sel = [
            str(x) for x in self.selected_note_ids if self._graph_note_dict(str(x))
        ]
        if len(ids) < 1 and len(note_ids_sel) < 1:
            return None
        self._checkpoint_before_mutation(UndoScope(full=False, groups_full=True))
        take = set(ids)
        take_notes = set(note_ids_sel)
        for g in self.graph_groups:
            g["node_ids"] = [str(x) for x in g.get("node_ids", []) if str(x) not in take]
            g["note_ids"] = [str(x) for x in g.get("note_ids", []) if str(x) not in take_notes]
        self._prune_empty_groups()
        gid = f"g_{uuid.uuid4().hex}"
        ttl = (title or "").strip() or f"Group {len(self.graph_groups) + 1}"
        self.graph_groups.append(
            {
                "id": gid,
                "title": ttl[:200],
                "node_ids": list(ids),
                "note_ids": list(note_ids_sel),
                "collapsed": False,
                "compact_x": 0.0,
                "compact_y": 0.0,
            }
        )
        self.selected_group_ids = {gid}
        self.selected_ids.clear()
        self.selected_note_ids.clear()
        self._sync_selected_id()
        return gid

    def remove_graph_group(self, gid: str) -> None:
        if not any(str(g.get("id", "")) == gid for g in self.graph_groups):
            return
        self._checkpoint_before_mutation(UndoScope(full=False, groups_full=True))
        self.graph_groups = [g for g in self.graph_groups if str(g.get("id", "")) != gid]
        self.selected_group_ids.discard(gid)

    def rename_graph_group(self, gid: str, title: str) -> None:
        g = self._group_by_id(gid)
        if not g:
            return
        self._checkpoint_before_mutation(UndoScope(full=False, groups_full=True))
        g["title"] = str(title)[:200]

    def toggle_graph_group_collapsed(self, gid: str) -> None:
        g = self._group_by_id(gid)
        if not g:
            return
        self._checkpoint_before_mutation(UndoScope(full=False, groups_full=True))
        if g.get("collapsed"):
            g["collapsed"] = False
        else:
            bb = self._group_content_bbox_graph(g)
            if bb:
                x0, y0, x1, y1 = bb
                cx = (x0 + x1) * 0.5
                cy = (y0 + y1) * 0.5
                g["compact_x"] = cx - GRAPH_GROUP_COMPACT_W * 0.5
                g["compact_y"] = cy - GRAPH_GROUP_COMPACT_H * 0.5
            g["collapsed"] = True

    def _collapsed_group_for_node(self, nid: str) -> Optional[Dict[str, Any]]:
        for g in self.graph_groups:
            if not g.get("collapsed"):
                continue
            if str(nid) in {str(x) for x in g.get("node_ids", [])}:
                return g
        return None

    def _same_collapsed_group(self, id_a: str, id_b: str) -> bool:
        ga = self._collapsed_group_for_node(id_a)
        gb = self._collapsed_group_for_node(id_b)
        if ga is None or gb is None:
            return False
        return str(ga.get("id", "")) == str(gb.get("id", ""))

    def _compact_rect_graph(self, g: Dict[str, Any]) -> Tuple[float, float, float, float]:
        rx = float(g.get("compact_x", 0.0))
        ry = float(g.get("compact_y", 0.0))
        return rx, ry, GRAPH_GROUP_COMPACT_W, GRAPH_GROUP_COMPACT_H

    def _compact_center_graph(self, g: Dict[str, Any]) -> Tuple[float, float]:
        rx, ry, rw, rh = self._compact_rect_graph(g)
        return rx + rw * 0.5, ry + rh * 0.5

    def _edge_screen_endpoints(
        self,
        n: Node,
        sport: str,
        tn: Node,
        tport: str,
        port_cache: Dict[str, Tuple[Dict[str, Tuple[float, float]], Dict[str, Tuple[float, float]]]],
    ) -> Optional[Tuple[float, float, float, float]]:
        if self._same_collapsed_group(n.id, tn.id):
            return None
        if n.id not in port_cache or tn.id not in port_cache:
            return None
        _, outs = port_cache[n.id]
        tins, _ = port_cache[tn.id]
        if sport not in outs or tport not in tins:
            return None
        raw_sx, raw_sy = outs[sport]
        raw_tx, raw_ty = tins[tport]
        gs = self._collapsed_group_for_node(n.id)
        gt = self._collapsed_group_for_node(tn.id)
        tgt_for_src = (raw_tx, raw_ty)
        if gt is not None:
            tgt_for_src = self._compact_center_graph(gt)
        src_for_tgt = (raw_sx, raw_sy)
        if gs is not None:
            src_for_tgt = self._compact_center_graph(gs)
        sgx, sgy = raw_sx, raw_sy
        tgx, tgy = raw_tx, raw_ty
        if gs is not None:
            rx, ry, rw, rh = self._compact_rect_graph(gs)
            ccx, ccy = self._compact_center_graph(gs)
            sgx, sgy = ray_exit_rect_center_to_target(
                ccx, ccy, tgt_for_src[0], tgt_for_src[1], rx, ry, rw, rh
            )
        if gt is not None:
            rx, ry, rw, rh = self._compact_rect_graph(gt)
            ccx, ccy = self._compact_center_graph(gt)
            tgx, tgy = ray_exit_rect_center_to_target(
                ccx, ccy, src_for_tgt[0], src_for_tgt[1], rx, ry, rw, rh
            )
        sx, sy = self.graph_to_screen(sgx, sgy)
        tx, ty = self.graph_to_screen(tgx, tgy)
        return sx, sy, tx, ty

    def groups_intersecting_marquee_screen(
        self, lx0: float, ly0: float, lx1: float, ly1: float
    ) -> Set[str]:
        mx0, mx1 = (min(lx0, lx1), max(lx0, lx1))
        my0, my1 = (min(ly0, ly1), max(ly0, ly1))
        out: Set[str] = set()
        for g in self.graph_groups:
            gid = str(g.get("id", ""))
            if not gid:
                continue
            if g.get("collapsed"):
                sx0, sy0, sw, sh = self._group_compact_screen_rect(g)
            else:
                fr = self._group_expanded_frame_graph(g)
                if fr is None:
                    continue
                fx0, fy0, fx1, fy1 = fr
                sx0, sy0 = self.graph_to_screen(fx0, fy0)
                sx1, sy1 = self.graph_to_screen(fx1, fy1)
                sw = sx1 - sx0
                sh = sy1 - sy0
            if sx0 + sw < mx0 or sx0 > mx1 or sy0 + sh < my0 or sy0 > my1:
                continue
            out.add(gid)
        return out

    def _node_screen_aabb(self, node: Node) -> Tuple[float, float, float, float]:
        x0g, y0g, x1g, y1g = self.node_rect(node)
        sx0 = min(x0g, x1g) * self.zoom + self.pan_x
        sx1 = max(x0g, x1g) * self.zoom + self.pan_x
        sy0 = min(y0g, y1g) * self.zoom + self.pan_y
        sy1 = max(y0g, y1g) * self.zoom + self.pan_y
        return sx0, sy0, sx1, sy1

    def nodes_intersecting_marquee_screen(
        self, lx0: float, ly0: float, lx1: float, ly1: float
    ) -> Set[str]:
        """lx, ly — локальные координаты viewport; прямоугольник выделения (любой порядок углов)."""
        mx0, mx1 = (min(lx0, lx1), max(lx0, lx1))
        my0, my1 = (min(ly0, ly1), max(ly0, ly1))
        out: Set[str] = set()
        with self.lock:
            nodes_list = list(self.engine.nodes)
        collapsed = self._collapsed_node_ids()
        for n in nodes_list:
            if n.id in collapsed:
                continue
            sx0, sy0, sx1, sy1 = self._node_screen_aabb(n)
            if sx1 < mx0 or sx0 > mx1 or sy1 < my0 or sy0 > my1:
                continue
            out.add(n.id)
        return out

    def _note_layout_graph(self, note: Dict[str, Any]) -> Tuple[float, float, float, float]:
        """
        Геометрия заметки в координатах графа (как note['width']):
        (w_g, inner_w, h_inner, h_total).
        """
        from PySide6.QtGui import QFont, QTextDocument

        w_g = float(note.get("width", GRAPH_NOTE_DEFAULT_WIDTH))
        w_g = max(GRAPH_NOTE_WIDTH_MIN, min(GRAPH_NOTE_WIDTH_MAX, w_g))
        pad = GRAPH_NOTE_PAD_GRAPH
        inner_w = max(4.0, w_g - 2.0 * pad)
        text = str(note.get("text", ""))[:GRAPH_NOTE_TEXT_MAX]
        fs = max(1, int(round(GRAPH_NOTE_FONT_GRAPH)))
        font = QFont()
        font.setPixelSize(fs)
        doc = QTextDocument()
        doc.setDefaultFont(font)
        doc.setPlainText(text)
        doc.setTextWidth(inner_w)
        h_inner = float(doc.size().height())
        h_total = h_inner + 2.0 * pad
        return (w_g, inner_w, h_inner, h_total)

    def _note_screen_metrics(self, note: Dict[str, Any]) -> Tuple[float, float, float, float]:
        """Локальные экранные координаты: левый верх, ширина, высота блока заметки."""
        w_g, _inner_w, _h_inner, h_total_g = self._note_layout_graph(note)
        gx = float(note.get("x", 0.0))
        gy = float(note.get("y", 0.0))
        sx0, sy0 = self.graph_to_screen(gx, gy)
        z = self.zoom
        return (sx0, sy0, w_g * z, h_total_g * z)

    def hit_test_note_resize(self, mx: float, my: float) -> Optional[str]:
        """Правый край выделенной заметки — изменение ширины."""
        hr = GRAPH_NOTE_RESIZE_HANDLE_PX
        order = self._notes_z_order_bottom_to_top()
        for note in reversed(order):
            nid = str(note.get("id", ""))
            if nid not in self.selected_note_ids:
                continue
            sx0, sy0, w_px, h_total = self._note_screen_metrics(note)
            if not (sy0 <= my < sy0 + h_total):
                continue
            left = sx0 + max(0.0, w_px - hr)
            if left <= mx < sx0 + w_px:
                return nid
        return None

    def hit_test_note(self, mx: float, my: float) -> Optional[str]:
        order = self._notes_z_order_bottom_to_top()
        for note in reversed(order):
            sx0, sy0, w_px, h_total = self._note_screen_metrics(note)
            if sx0 <= mx < sx0 + w_px and sy0 <= my < sy0 + h_total:
                return str(note["id"])
        return None

    def notes_intersecting_marquee_screen(
        self, lx0: float, ly0: float, lx1: float, ly1: float
    ) -> Set[str]:
        mx0, mx1 = (min(lx0, lx1), max(lx0, lx1))
        my0, my1 = (min(ly0, ly1), max(ly0, ly1))
        cnotes = self._collapsed_note_ids()
        out: Set[str] = set()
        for note in self.graph_notes:
            nid = str(note.get("id", ""))
            if nid in cnotes:
                continue
            sx0, sy0, w_px, h_total = self._note_screen_metrics(note)
            sx1, sy1 = sx0 + w_px, sy0 + h_total
            if sx1 < mx0 or sx0 > mx1 or sy1 < my0 or sy0 > my1:
                continue
            out.add(str(note["id"]))
        return out

    def add_graph_note(
        self,
        x: float,
        y: float,
        text: str = "",
        width: Optional[float] = None,
    ) -> str:
        self._checkpoint_before_mutation(UndoScope(full=False, notes_full=True))
        nid = f"n_{uuid.uuid4().hex}"
        w = GRAPH_NOTE_DEFAULT_WIDTH if width is None else float(width)
        w = max(GRAPH_NOTE_WIDTH_MIN, min(GRAPH_NOTE_WIDTH_MAX, w))
        self.graph_notes.append(
            {
                "id": nid,
                "x": float(x),
                "y": float(y),
                "text": str(text)[:GRAPH_NOTE_TEXT_MAX],
                "width": w,
            }
        )
        return nid

    def _remove_graph_notes_impl(self, ids: Set[str]) -> None:
        if not ids:
            return
        self.graph_notes = [n for n in self.graph_notes if str(n.get("id", "")) not in ids]
        self.selected_note_ids -= ids
        for nid in ids:
            self._prune_groups_for_removed_note(str(nid))

    def remove_graph_notes(self, ids: Set[str]) -> None:
        if not ids:
            return
        self._checkpoint_before_mutation(UndoScope(full=False, notes_full=True))
        self._remove_graph_notes_impl(ids)

    def set_graph_note_text(self, nid: str, new_text: str) -> None:
        nt = str(new_text)[:GRAPH_NOTE_TEXT_MAX]
        for n in self.graph_notes:
            if str(n.get("id", "")) == nid:
                if str(n.get("text", "")) == nt:
                    return
                self._checkpoint_before_mutation(
                    UndoScope(full=False, notes_full=True)
                )
                n["text"] = nt
                return

    def _graph_note_positions_map(self) -> Dict[str, Tuple[float, float]]:
        return {
            str(n["id"]): (float(n["x"]), float(n["y"]))
            for n in self.graph_notes
            if n.get("id")
        }

    def clear_connections(self, node: Node) -> None:
        """Удалить все входящие и исходящие связи узла, сам узел оставить."""
        self._checkpoint_before_mutation(
            UndoScope(full=False, node_ids={node.id}, edges_full=True)
        )
        with self.lock:
            # Исходящие связи выделенного узла
            for port in list(node.output_ports):
                node.output_connections[port] = []

            # Входящие связи на выделенный узел из остальных узлов
            for n in self.engine.nodes:
                if n is node:
                    continue
                for port in list(n.output_ports):
                    conns = n.output_connections[port]
                    n.output_connections[port] = [
                        (t, tp) for t, tp in conns if t is not node
                    ]
            self.selected_connections = {
                c for c in self.selected_connections if c[0] != node.id and c[2] != node.id
            }
        self.mark_worker_graph_dirty()

    def clear_all_port_data(self) -> None:
        """Очистить очереди данных всех входных портов у всех узлов."""
        with self.lock:
            nodes_list = list(self.engine.nodes)
        for n in nodes_list:
            with n.queue_lock:
                for port in list(n.input_ports):
                    q = n.input_queues.get(port)
                    if q is not None:
                        q.clear()

    def copy_selected_to_clipboard(self) -> bool:
        with self.lock:
            selected_ids = set(self.selected_ids)
            sel_note_ids = set(self.selected_note_ids)
            sel_group_ids = set(self.selected_group_ids)
            for g in self.graph_groups:
                if str(g.get("id", "")) in sel_group_ids:
                    for nid in g.get("node_ids", []):
                        selected_ids.add(str(nid))
                    for ntid in g.get("note_ids", []):
                        sel_note_ids.add(str(ntid))
            nodes = [n for n in self.engine.nodes if n.id in selected_ids]
            sel_notes = [
                nt
                for nt in self.graph_notes
                if str(nt.get("id", "")) in sel_note_ids
            ]
            if not nodes and not sel_notes:
                return False

            groups_clip: List[Dict[str, Any]] = []
            for g in self.graph_groups:
                gid = str(g.get("id", ""))
                if not gid or gid not in sel_group_ids:
                    continue
                members = [str(x) for x in g.get("node_ids", [])]
                nmem = [str(x) for x in g.get("note_ids", [])]
                if any(m not in selected_ids for m in members):
                    continue
                if any(m not in sel_note_ids for m in nmem):
                    continue
                if len(members) < 1 and len(nmem) < 1:
                    continue
                groups_clip.append(
                    {
                        "title": str(g.get("title", "Group"))[:200],
                        "collapsed": bool(g.get("collapsed")),
                        "compact_x": float(g.get("compact_x", 0.0)),
                        "compact_y": float(g.get("compact_y", 0.0)),
                        "node_old_ids": list(members),
                        "note_old_ids": list(nmem),
                    }
                )

            xs: List[float] = []
            ys: List[float] = []
            for n in nodes:
                xs.append(float(self.positions[n.id][0]))
                ys.append(float(self.positions[n.id][1]))
            for nt in sel_notes:
                xs.append(float(nt.get("x", 0.0)))
                ys.append(float(nt.get("y", 0.0)))
            min_x = min(xs)
            min_y = min(ys)

            nodes_payload: List[Dict[str, Any]] = []
            edges_payload: List[Dict[str, str]] = []

            for n in nodes:
                getter = getattr(n, "get_save_payload", None)
                save_payload = None
                if callable(getter):
                    try:
                        save_payload = getter()
                    except Exception:
                        save_payload = None
                nodes_payload.append(
                    {
                        "old_id": n.id,
                        "type": n.__class__.__name__,
                        "name": n.name,
                        "x": float(self.positions[n.id][0]),
                        "y": float(self.positions[n.id][1]),
                        "params": n.get_all_params(),
                        "save": save_payload,
                    }
                )
                for sport, conns in n.output_connections.items():
                    for tgt, tport in conns:
                        if tgt.id in selected_ids:
                            edges_payload.append(
                                {
                                    "from_id": n.id,
                                    "from_port": sport,
                                    "to_id": tgt.id,
                                    "to_port": tport,
                                }
                            )

            notes_payload: List[Dict[str, Any]] = []
            for nt in sel_notes:
                try:
                    nw = float(nt.get("width", GRAPH_NOTE_DEFAULT_WIDTH))
                except (TypeError, ValueError):
                    nw = GRAPH_NOTE_DEFAULT_WIDTH
                nw = max(GRAPH_NOTE_WIDTH_MIN, min(GRAPH_NOTE_WIDTH_MAX, nw))
                notes_payload.append(
                    {
                        "old_id": str(nt.get("id", "")),
                        "x": float(nt.get("x", 0.0)),
                        "y": float(nt.get("y", 0.0)),
                        "text": str(nt.get("text", ""))[:GRAPH_NOTE_TEXT_MAX],
                        "width": nw,
                    }
                )

        self._clipboard_graph = {
            "origin": (min_x, min_y),
            "nodes": nodes_payload,
            "edges": edges_payload,
            "notes": notes_payload,
            "groups": groups_clip,
        }
        return True

    def cut_selected_to_clipboard(self) -> bool:
        if not self.copy_selected_to_clipboard():
            return False
        from graph_io import export_edges_list, export_node_record

        prev_notes = copy.deepcopy(self.graph_notes)
        prev_groups = copy.deepcopy(self.graph_groups)
        prev_edges = export_edges_list(self)
        prev_selected_ids = set(self.selected_ids)
        prev_selected_id = self.selected_id
        prev_selected_note_ids = set(self.selected_note_ids)
        prev_selected_group_ids = set(self.selected_group_ids)
        prev_view = {
            "zoom": float(self.zoom),
            "pan_x": float(self.pan_x),
            "pan_y": float(self.pan_y),
        }
        prev_graph_document_path = self.graph_document_path

        nodes_map: Dict[str, Any] = {}
        for nid in list(self.selected_ids):
            n = self._by_id(nid)
            if n is not None:
                nodes_map[str(nid)] = export_node_record(self, n)

        nids_cut = set(self.selected_note_ids)
        if nids_cut:
            self._remove_graph_notes_impl(nids_cut)
        for nid in list(self.selected_ids):
            n = self._by_id(nid)
            if n is not None:
                self._purge_node(n)

        self.selected_ids.clear()
        self.selected_note_ids.clear()
        self.selected_group_ids.clear()
        self._sync_selected_id()
        self.mark_worker_graph_dirty()

        undo_snap: Dict[str, Any] = {
            "kind": "partial",
            "pos_only": False,
            "nodes": nodes_map,
            "edges": prev_edges,
            "notes": prev_notes,
            "groups": prev_groups,
            "view": prev_view,
            "selected_ids": list(prev_selected_ids),
            "selected_id": prev_selected_id,
            "selected_note_ids": list(prev_selected_note_ids),
            "selected_group_ids": list(prev_selected_group_ids),
            "graph_document_path": prev_graph_document_path,
        }
        undo_snap["_fp"] = self._snapshot_fingerprint_unified(undo_snap)
        self._append_undo_state(undo_snap)
        self._redo_stack.clear()
        return True

    def paste_from_clipboard(self, gx: float, gy: float) -> bool:
        clip = self._clipboard_graph
        if not clip:
            return False
        nodes_payload = list(clip.get("nodes", []))
        notes_payload = list(clip.get("notes", []))
        if not nodes_payload and not notes_payload:
            return False
        # Вставка: не делаем полный снимок графа, а сохраняем undo как:
        # - ids новых узлов (для undo-удаления)
        # - pre-paste selection/view + notes/groups (чтобы убрать вставленные UI-заметки/группы)
        prev_selected_ids = set(self.selected_ids)
        prev_selected_id = self.selected_id
        prev_selected_note_ids = set(self.selected_note_ids)
        prev_selected_group_ids = set(self.selected_group_ids)
        prev_notes = copy.deepcopy(self.graph_notes)
        prev_groups = copy.deepcopy(self.graph_groups)
        prev_view = {
            "zoom": float(self.zoom),
            "pan_x": float(self.pan_x),
            "pan_y": float(self.pan_y),
        }
        prev_graph_document_path = self.graph_document_path
        ox, oy = clip.get("origin", (0.0, 0.0))
        dx = float(gx) - float(ox)
        dy = float(gy) - float(oy)

        from graph_io import _create_node

        id_map: Dict[str, Node] = {}
        new_node_ids: Set[str] = set()
        for ent in nodes_payload:
            node = _create_node(
                str(ent.get("type", "")),
                dict(ent.get("params", {})),
                ent.get("name"),
            )
            nx = float(ent.get("x", 0.0)) + dx
            ny = float(ent.get("y", 0.0)) + dy
            self.add_node(node, nx, ny, record_undo=False)
            new_node_ids.add(str(node.id))
            loader = getattr(node, "load_save_payload", None)
            if callable(loader):
                save_payload = ent.get("save")
                if save_payload is not None:
                    try:
                        loader(save_payload)
                    except Exception:
                        pass
            id_map[str(ent.get("old_id", ""))] = node

        for e in clip.get("edges", []):
            src = id_map.get(str(e.get("from_id", "")))
            dst = id_map.get(str(e.get("to_id", "")))
            if src is None or dst is None:
                continue
            try:
                src.connect(dst, str(e.get("from_port", "")), str(e.get("to_port", "")))
            except Exception:
                pass

        note_id_map: Dict[str, str] = {}
        new_note_ids: List[str] = []
        for ent in notes_payload:
            try:
                nw = float(ent.get("width", GRAPH_NOTE_DEFAULT_WIDTH))
            except (TypeError, ValueError):
                nw = GRAPH_NOTE_DEFAULT_WIDTH
            nw = max(GRAPH_NOTE_WIDTH_MIN, min(GRAPH_NOTE_WIDTH_MAX, nw))
            nid = f"n_{uuid.uuid4().hex}"
            self.graph_notes.append(
                {
                    "id": nid,
                    "x": float(ent.get("x", 0.0)) + dx,
                    "y": float(ent.get("y", 0.0)) + dy,
                    "text": str(ent.get("text", ""))[:GRAPH_NOTE_TEXT_MAX],
                    "width": nw,
                }
            )
            new_note_ids.append(nid)
            oid = str(ent.get("old_id", ""))
            if oid:
                note_id_map[oid] = nid

        new_group_ids: List[str] = []
        for gc in clip.get("groups", []) or []:
            olds = [str(x) for x in gc.get("node_old_ids", [])]
            new_member_ids: List[str] = []
            for oid in olds:
                node = id_map.get(oid)
                if node is None:
                    new_member_ids = []
                    break
                new_member_ids.append(node.id)
            new_note_mem: List[str] = []
            for oid in gc.get("note_old_ids", []) or []:
                nn = note_id_map.get(str(oid))
                if nn:
                    new_note_mem.append(nn)
            if len(new_member_ids) < 1 and len(new_note_mem) < 1:
                continue
            if len(olds) > 0 and len(new_member_ids) < 1:
                continue
            ngid = f"g_{uuid.uuid4().hex}"
            self.graph_groups.append(
                {
                    "id": ngid,
                    "title": str(gc.get("title", "Group"))[:200],
                    "node_ids": new_member_ids,
                    "note_ids": new_note_mem,
                    "collapsed": bool(gc.get("collapsed")),
                    "compact_x": float(gc.get("compact_x", 0.0)) + dx,
                    "compact_y": float(gc.get("compact_y", 0.0)) + dy,
                }
            )
            new_group_ids.append(ngid)

        self.selected_ids = {n.id for n in id_map.values()}
        self.selected_note_ids = set(new_note_ids)
        self.selected_group_ids = set(new_group_ids)
        self._sync_selected_id()
        self.mark_worker_graph_dirty()

        # Добавляем undo entry для вставки.
        # redo-sостояние будет "снято" стандартным механизмом при первом undo.
        undo_snap: Dict[str, Any] = {
            "kind": "partial",
            "pos_only": False,
            # Undo удаляет только новые узлы по их id.
            "nodes": {nid: None for nid in new_node_ids},
            # Если узлов нет, то edges можно не включать — вставка их не меняет.
            "edges": [] if new_node_ids else None,
            # `edges=[]` в этом undo-снимке является плейсхолдером для scope при redo,
            # но при undo не нужно затирать все связи графа.
            "edges_placeholder": bool(new_node_ids),
            # Undo вернёт notes/groups к pre-paste состоянию.
            "notes": prev_notes,
            "groups": prev_groups,
            "view": prev_view,
            "selected_ids": list(prev_selected_ids),
            "selected_id": prev_selected_id,
            "selected_note_ids": list(prev_selected_note_ids),
            "selected_group_ids": list(prev_selected_group_ids),
            "graph_document_path": prev_graph_document_path,
        }
        # fingerprint, чтобы _history_state_equal работал корректно
        undo_snap["_fp"] = self._snapshot_fingerprint_unified(undo_snap)
        self._append_undo_state(undo_snap)
        self._redo_stack.clear()
        return True

    def node_rect(self, node: Node) -> Tuple[float, float, float, float]:
        x, y = self.positions[node.id]
        w, h = _node_size(node)
        return x, y, x + w, y + h

    def _port_positions(
        self, node: Node
    ) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, Tuple[float, float]]]:
        x0, y0, x1, y1 = self.node_rect(node)
        ins = {}
        outs = {}
        in_list = sorted(node.input_ports)
        out_list = sorted(node.output_ports)
        n_in = len(in_list)
        n_out = len(out_list)
        for i, name in enumerate(in_list):
            t = (i + 0.5) / max(n_in, 1)
            py = y0 + NODE_HEADER_H + 4 + t * (y1 - y0 - NODE_HEADER_H - 8)
            ins[name] = (x0, py)
        for i, name in enumerate(out_list):
            t = (i + 0.5) / max(n_out, 1)
            py = y0 + NODE_HEADER_H + 4 + t * (y1 - y0 - NODE_HEADER_H - 8)
            outs[name] = (x1, py)
        return ins, outs

    def hit_test_port(
        self, mx: float, my: float
    ) -> Optional[Tuple[Node, str, str]]:
        """mx, my — локальные координаты viewport. Возвращает (node, port_name, 'in'|'out') или None."""
        with self.lock:
            nodes_list = list(self.engine.nodes)
        order = list(reversed(self._nodes_z_order_bottom_to_top(nodes_list)))
        r2 = float(PORT_RADIUS) ** 2
        for node in order:
            ins, outs = self._port_positions(node)
            for name, (px, py) in ins.items():
                sx, sy = self.graph_to_screen(px, py)
                if (sx - mx) ** 2 + (sy - my) ** 2 <= r2:
                    return (node, name, "in")
            for name, (px, py) in outs.items():
                sx, sy = self.graph_to_screen(px, py)
                if (sx - mx) ** 2 + (sy - my) ** 2 <= r2:
                    return (node, name, "out")
        return None

    def hit_test_body(self, mx: float, my: float) -> Optional[Node]:
        gx, gy = self.screen_to_graph(mx, my)
        with self.lock:
            nodes_list = list(self.engine.nodes)
        for node in reversed(self._nodes_z_order_bottom_to_top(nodes_list)):
            x0, y0, x1, y1 = self.node_rect(node)
            if x0 <= gx <= x1 and y0 <= gy <= y1:
                ins, outs = self._port_positions(node)
                for px, py in list(ins.values()) + list(outs.values()):
                    sx, sy = self.graph_to_screen(px, py)
                    if (sx - mx) ** 2 + (sy - my) ** 2 <= PORT_RADIUS ** 2:
                        return None
                return node
        return None

    def hit_test_connection(
        self, mx: float, my: float, threshold_px: float = 8.0
    ) -> Optional[Tuple[str, str, str, str]]:
        with self.lock:
            nodes_list = list(self.engine.nodes)
        node_by_id = {n.id: n for n in nodes_list}
        port_cache: Dict[str, Tuple[Dict[str, Tuple[float, float]], Dict[str, Tuple[float, float]]]] = {}
        for n in nodes_list:
            port_cache[n.id] = self._port_positions(n)
        best: Optional[Tuple[str, str, str, str]] = None
        best_d2 = float(threshold_px) * float(threshold_px)

        for n in nodes_list:
            _, outs = port_cache[n.id]
            for sport, targets in n.output_connections.items():
                if sport not in outs:
                    continue
                for tgt, tport in targets:
                    tn = node_by_id.get(tgt.id)
                    if tn is None:
                        continue
                    ends = self._edge_screen_endpoints(n, sport, tn, tport, port_cache)
                    if ends is None:
                        continue
                    sx, sy, tx, ty = ends
                    vx = tx - sx
                    vy = ty - sy
                    seg2 = vx * vx + vy * vy
                    if seg2 <= 1e-6:
                        t = 0.0
                    else:
                        t = ((mx - sx) * vx + (my - sy) * vy) / seg2
                        t = max(0.0, min(1.0, t))
                    px = sx + t * vx
                    py = sy + t * vy
                    d2 = (mx - px) ** 2 + (my - py) ** 2
                    if d2 <= best_d2:
                        best_d2 = d2
                        best = (n.id, sport, tgt.id, tport)
        return best

    def delete_selected_connections(self) -> bool:
        to_delete = set(self.selected_connections)
        if not to_delete:
            return False
        touched: Set[str] = set()
        for src_id, _sport, dst_id, _dport in to_delete:
            touched.add(str(src_id))
            touched.add(str(dst_id))
        self._checkpoint_before_mutation(
            UndoScope(full=False, node_ids=touched, edges_full=True)
        )
        with self.lock:
            nodes_list = list(self.engine.nodes)
            node_by_id = {n.id: n for n in nodes_list}
            for src_id, sport, dst_id, dport in to_delete:
                src = node_by_id.get(src_id)
                if src is None or sport not in src.output_connections:
                    continue
                src.output_connections[sport] = [
                    (t, tp)
                    for (t, tp) in src.output_connections[sport]
                    if not (t.id == dst_id and tp == dport)
                ]
        self.selected_connections.clear()
        self.mark_worker_graph_dirty()
        return True

    def try_connect(self, src: Node, src_port: str, dst: Node, dst_port: str) -> bool:
        if src is dst:
            return False
        self._checkpoint_before_mutation(
            UndoScope(
                full=False,
                node_ids={src.id, dst.id},
                edges_full=True,
            )
        )
        try:
            src.connect(dst, src_port, dst_port)
            self.mark_worker_graph_dirty()
            return True
        except ValueError:
            return False

    def _graph_render_signature(self) -> Tuple[Any, ...]:
        with self.lock:
            pl = tuple(
                sorted(
                    (k, round(self.positions[k][0], 4), round(self.positions[k][1], 4))
                    for k in self.positions
                )
            )
            nodes_list = list(self.engine.nodes)
        edges: List[Tuple[str, str, str, str]] = []
        for n in nodes_list:
            for sport, targets in n.output_connections.items():
                for tgt, tport in targets:
                    edges.append((n.id, sport, tgt.id, tport))
        esig = tuple(sorted(edges))
        wf: Optional[Tuple[str, str]] = None
        if self.wire_from:
            wf = (self.wire_from[0].id, self.wire_from[1])
        # Важно: не включать self.mouse — иначе кеш сбрасывается на каждый пиксель движения
        # и весь граф перерисовывается через PIL (тяжёло, UI лагает).
        notes_sig = tuple(
            (
                str(n.get("id", "")),
                round(float(n.get("x", 0.0)), 4),
                round(float(n.get("y", 0.0)), 4),
                len(str(n.get("text", ""))),
                hash(str(n.get("text", ""))),
                round(float(n.get("width", GRAPH_NOTE_DEFAULT_WIDTH)), 2),
            )
            for n in self.graph_notes
        )
        groups_sig = tuple(
            (
                str(g.get("id", "")),
                str(g.get("title", ""))[:80],
                bool(g.get("collapsed")),
                round(float(g.get("compact_x", 0.0)), 3),
                round(float(g.get("compact_y", 0.0)), 3),
                tuple(sorted(str(x) for x in g.get("node_ids", []))),
                tuple(sorted(str(x) for x in g.get("note_ids", []))),
            )
            for g in self.graph_groups
        )
        return (
            self.view_w,
            self.view_h,
            round(self.zoom, 6),
            round(self.pan_x, 3),
            round(self.pan_y, 3),
            self._graph_palette,
            get_ui_language(),
            tuple(sorted(self.selected_ids)),
            tuple(sorted(self.selected_note_ids)),
            tuple(sorted(self.selected_connections)),
            wf,
            pl,
            esig,
            notes_sig,
            groups_sig,
            tuple(sorted(self.selected_group_ids)),
        )

    def _draw_wire_preview_qt(self, p: Any, tc: Dict[str, Tuple[int, int, int]]) -> None:
        if not self.wire_from:
            return
        sn, sp = self.wire_from
        with self.lock:
            _, outs = self._port_positions(sn)
        if sp not in outs:
            return
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QColor, QPen

        sx, sy = self.graph_to_screen(*outs[sp])
        vw, vh = self.view_w, self.view_h
        mx, my = float(self.mouse[0]), float(self.mouse[1])
        mx = max(0, min(vw - 1, mx))
        my = max(0, min(vh - 1, my))
        lw = max(1, min(6, int(2 * self.zoom)))
        p.setPen(QPen(QColor(*tc["wire_preview"]), lw, Qt.PenStyle.SolidLine))
        p.drawLine(int(round(sx)), int(round(sy)), int(round(mx)), int(round(my)))

    def _draw_marquee_qt(self, p: Any, tc: Dict[str, Tuple[int, int, int]]) -> None:
        if not self.marquee_active:
            return
        x0 = float(min(self.marquee_x0, self.marquee_x1))
        x1 = float(max(self.marquee_x0, self.marquee_x1))
        y0 = float(min(self.marquee_y0, self.marquee_y1))
        y1 = float(max(self.marquee_y0, self.marquee_y1))
        if (x1 - x0) < 0.5 and (y1 - y0) < 0.5:
            return
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QColor, QPen

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(*tc["marquee"]), 1, Qt.PenStyle.SolidLine))
        p.drawRect(
            int(round(x0)),
            int(round(y0)),
            int(round(x1 - x0)),
            int(round(y1 - y0)),
        )

    def _qt_paint_node(
        self,
        pp: Any,
        node: Node,
        port_cache: Dict[str, Tuple[Dict[str, Tuple[float, float]], Dict[str, Tuple[float, float]]]],
        tc: Dict[str, Tuple[int, int, int]],
        lw: int,
        font: Any,
        fm: Any,
        pr: float,
        d: int,
    ) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QColor, QPen

        x0, y0, x1, y1 = self.node_rect(node)
        sx0, sy0 = self.graph_to_screen(x0, y0)
        sx1, sy1 = self.graph_to_screen(x1, y1)
        sx0i = int(round(sx0))
        sy0i = int(round(sy0))
        sx1i = int(round(sx1))
        sy1i = int(round(sy1))
        sel = node.id in self.selected_ids
        fill = tc["node_hi"] if sel else tc["node"]
        pp.setBrush(QColor(*fill))
        pp.setPen(QPen(QColor(*tc["border"]), lw))
        pp.drawRect(sx0i, sy0i, max(1, sx1i - sx0i), max(1, sy1i - sy0i))
        sh = int(round(NODE_HEADER_H * self.zoom))
        pp.setBrush(QColor(*tc["hdr"]))
        pp.setPen(QPen(QColor(*tc["border"]), 1))
        pp.drawRect(sx0i, sy0i, max(1, sx1i - sx0i), max(1, sh))
        label = graph_node_display_title(node)
        pp.setPen(QPen(QColor(*tc["text"]), 1))
        pp.setFont(font)
        pp.drawText(sx0i + 6, sy0i + 4 + fm.ascent(), label)
        ins, outs = port_cache[node.id]
        for name, (px, py) in ins.items():
            cx, cy = self.graph_to_screen(px, py)
            cxi = int(round(cx))
            cyi = int(round(cy))
            pp.setBrush(QColor(*tc["in_port"]))
            pp.setPen(QPen(QColor(*tc["in_ring"]), 1))
            pp.drawEllipse(int(round(cxi - pr)), int(round(cyi - pr)), d, d)
            pp.setPen(QPen(QColor(*tc["text"]), 1))
            pp.drawText(cxi + 10, cyi - 7 + fm.ascent(), name)
        for name, (px, py) in outs.items():
            cx, cy = self.graph_to_screen(px, py)
            cxi = int(round(cx))
            cyi = int(round(cy))
            pp.setBrush(QColor(*tc["out_port"]))
            pp.setPen(QPen(QColor(*tc["out_ring"]), 1))
            pp.drawEllipse(int(round(cxi - pr)), int(round(cyi - pr)), d, d)
            tw = fm.horizontalAdvance(name)
            pp.setPen(QPen(QColor(*tc["text"]), 1))
            pp.drawText(cxi - 10 - tw, cyi - 7 + fm.ascent(), name)

    def _qt_paint_note(
        self,
        pp: Any,
        note: Dict[str, Any],
        tc: Dict[str, Tuple[int, int, int]],
        z: float,
    ) -> None:
        from PySide6.QtCore import QRect, Qt
        from PySide6.QtGui import QColor, QFont, QPen, QTextDocument

        w_g, inner_w, h_inner, h_total_g = self._note_layout_graph(note)
        sx0, sy0 = self.graph_to_screen(float(note.get("x", 0.0)), float(note.get("y", 0.0)))
        w_px = w_g * z
        h_px = h_total_g * z
        pad_px = GRAPH_NOTE_PAD_GRAPH * z
        nid = str(note.get("id", ""))
        sel = nid in self.selected_note_ids
        text = str(note.get("text", ""))[:GRAPH_NOTE_TEXT_MAX]
        fs = max(1, int(round(GRAPH_NOTE_FONT_GRAPH)))
        nfont = QFont()
        nfont.setPixelSize(fs)
        ndoc = QTextDocument()
        ndoc.setDefaultFont(nfont)
        ndoc.setPlainText(text)
        ndoc.setTextWidth(inner_w)
        pp.setBrush(QColor(*tc["note_bg"]))
        bcol = tc["note_sel_border"] if sel else tc["note_border"]
        bw = 2 if sel else 1
        pp.setPen(QPen(QColor(*bcol), bw))
        pp.drawRect(
            int(round(sx0)),
            int(round(sy0)),
            int(round(w_px)),
            int(round(h_px)),
        )
        iw = max(1, int(round(inner_w)))
        ih = max(1, int(math.ceil(h_inner)))
        pp.save()
        pp.translate(sx0 + pad_px, sy0 + pad_px)
        pp.scale(z, z)
        cr = QRect(0, 0, iw, ih)
        pp.setClipRect(cr)
        ndoc.drawContents(pp, cr)
        pp.restore()
        if sel and w_px >= 16.0:
            hw = min(
                GRAPH_NOTE_RESIZE_HANDLE_PX,
                max(4.0, min(w_px * 0.22, w_px - 4.0)),
            )
            gx0 = sx0 + w_px - hw
            pp.setPen(Qt.PenStyle.NoPen)
            grip = QColor(*tc["note_border"])
            grip.setAlpha(200)
            pp.setBrush(grip)
            pp.drawRect(
                int(round(gx0)),
                int(round(sy0)),
                int(round(hw)),
                int(round(h_px)),
            )

    def render_qt(self, p: Any) -> None:
        tc = self._graph_theme_colors()
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPixmap

        vw, vh = self.view_w, self.view_h
        sig = self._graph_render_signature()
        if (
            self._render_cache_qpixmap is not None
            and self._render_cache_sig == sig
            and self._render_cache_qpixmap.width() == vw
            and self._render_cache_qpixmap.height() == vh
        ):
            p.drawPixmap(0, 0, self._render_cache_qpixmap)
            self._draw_wire_preview_qt(p, tc)
            self._draw_marquee_qt(p, tc)
            return

        lw = max(1, min(6, int(2 * self.zoom)))
        pm = QPixmap(vw, vh)
        pm.fill(QColor(*tc["bg"]))
        pp = QPainter(pm)
        pp.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        pp.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        font_px = int(max(6, min(40, round(self.font_config.size * self.zoom))))
        font = QFont()
        font.setPixelSize(font_px)
        pp.setFont(font)
        fm = QFontMetrics(font)
        pp.setPen(QPen(QColor(*tc["text"]), 1))
        pp.setBrush(Qt.BrushStyle.NoBrush)
        with self.lock:
            nodes_list = list(self.engine.nodes)
        port_cache: Dict[str, Tuple[Dict[str, Tuple[float, float]], Dict[str, Tuple[float, float]]]] = {}
        for n in nodes_list:
            port_cache[n.id] = self._port_positions(n)

        collapsed = self._collapsed_node_ids()
        z = self.zoom

        for n in nodes_list:
            for sport, targets in n.output_connections.items():
                _, outs = port_cache[n.id]
                if sport not in outs:
                    continue
                for tgt, tport in targets:
                    ends = self._edge_screen_endpoints(n, sport, tgt, tport, port_cache)
                    if ends is None:
                        continue
                    sx, sy, tx, ty = ends
                    ekey = (n.id, sport, tgt.id, tport)
                    color = tc["wire_sel"] if ekey in self.selected_connections else tc["wire"]
                    wpen = lw + 1 if ekey in self.selected_connections else lw
                    pp.setPen(QPen(QColor(*color), wpen, Qt.PenStyle.SolidLine))
                    pp.drawLine(
                        int(round(sx)),
                        int(round(sy)),
                        int(round(tx)),
                        int(round(ty)),
                    )

        pr = max(2.0, PORT_RADIUS * self.zoom)
        d = int(round(pr * 2.0))
        for n in self._nodes_z_order_bottom_to_top(nodes_list):
            self._qt_paint_node(pp, n, port_cache, tc, lw, font, fm, pr, d)
        for note in self._notes_z_order_bottom_to_top():
            self._qt_paint_note(pp, note, tc, z)

        for g in self.graph_groups:
            if g.get("collapsed"):
                continue
            fr = self._group_expanded_frame_graph(g)
            if fr is None:
                continue
            fx0, fy0, fx1, fy1 = fr
            sx0, sy0 = self.graph_to_screen(fx0, fy0)
            sx1, sy1 = self.graph_to_screen(fx1, fy1)
            gf = QColor(*tc["group_fill"])
            gf.setAlpha(100)
            pp.setPen(Qt.PenStyle.NoPen)
            pp.setBrush(gf)
            pp.drawRect(
                int(round(sx0)),
                int(round(sy0)),
                max(1, int(round(sx1 - sx0))),
                max(1, int(round(sy1 - sy0))),
            )
            pp.setBrush(Qt.BrushStyle.NoBrush)

            mids = {str(x) for x in g.get("node_ids", [])}
            for n in nodes_list:
                if n.id in collapsed or n.id not in mids:
                    continue
                self._qt_paint_node(pp, n, port_cache, tc, lw, font, fm, pr, d)
            nsids = {str(x) for x in g.get("note_ids", [])}
            for note in self.graph_notes:
                if str(note.get("id", "")) not in nsids:
                    continue
                self._qt_paint_note(pp, note, tc, z)

            gid = str(g.get("id", ""))
            gsel = gid in self.selected_group_ids
            fw = max(2, lw + 1) if gsel else max(1, lw)
            pp.setBrush(Qt.BrushStyle.NoBrush)
            pp.setPen(QPen(QColor(*tc["group_frame"]), fw))
            pp.drawRect(
                int(round(sx0)),
                int(round(sy0)),
                max(1, int(round(sx1 - sx0))),
                max(1, int(round(sy1 - sy0))),
            )
            ts = self._group_title_strip_graph(g)
            if ts is not None:
                tx0, ty0, tx1, ty1 = ts
                hx0, hy0 = self.graph_to_screen(tx0, ty0)
                hx1, hy1 = self.graph_to_screen(tx1, ty1)
                pp.setPen(Qt.PenStyle.NoPen)
                pp.setBrush(QColor(*tc["group_hdr"]))
                pp.drawRect(
                    int(round(hx0)),
                    int(round(hy0)),
                    max(1, int(round(hx1 - hx0))),
                    max(1, int(round(hy1 - hy0))),
                )
                ttl = str(g.get("title", "Group"))[:80]
                pp.setPen(QPen(QColor(*tc["text"]), 1))
                pp.setFont(font)
                pp.drawText(
                    int(round(hx0 + 4 * z)),
                    int(round(hy0 + 4 * z + fm.ascent())),
                    ttl,
                )

        for g in self.graph_groups:
            if not g.get("collapsed"):
                continue
            cx = float(g.get("compact_x", 0.0))
            cy = float(g.get("compact_y", 0.0))
            sx0, sy0 = self.graph_to_screen(cx, cy)
            wpx = GRAPH_GROUP_COMPACT_W * z
            hpx = GRAPH_GROUP_COMPACT_H * z
            gid = str(g.get("id", ""))
            gsel = gid in self.selected_group_ids
            pp.setBrush(QColor(*tc["group_hdr"]))
            pp.setPen(QPen(QColor(*tc["group_frame"]), max(2, lw + 1) if gsel else max(1, lw)))
            pp.drawRect(
                int(round(sx0)),
                int(round(sy0)),
                max(1, int(round(wpx))),
                max(1, int(round(hpx))),
            )
            ttl = str(g.get("title", "Group"))[:40]
            pp.setPen(QPen(QColor(*tc["text"]), 1))
            pp.setFont(font)
            pp.drawText(
                int(round(sx0 + 4 * z)),
                int(round(sy0 + 4 * z + fm.ascent())),
                ttl,
            )

        help_font = QFont()
        help_font.setPixelSize(self.font_config.size)
        pp.setFont(help_font)
        hfm = QFontMetrics(help_font)
        help_lines = [tr(f"graph_help_{i}") for i in range(1, 11)]
        line_h = max(16, self.font_config.size + 4)
        hy = vh - 16 - line_h * len(help_lines)
        pp.setPen(QPen(QColor(*tc["help"]), 1))
        for line in help_lines:
            pp.drawText(12, hy + hfm.ascent(), line)
            hy += line_h
        pp.end()

        self._render_cache_qpixmap = pm
        self._render_cache_sig = sig
        p.drawPixmap(0, 0, pm)
        self._draw_wire_preview_qt(p, tc)
        self._draw_marquee_qt(p, tc)

    def render(self, img: np.ndarray) -> None:
        """Legacy numpy path: оставлен для совместимости; граф-панель использует render_qt()."""
        if self._render_cache_sig is None:
            img[:, :, :] = self._graph_theme_colors()["bg"]
            return
        tc = self._graph_theme_colors()
        img[:, :, :] = tc["bg"]


def main() -> None:
    from node_editor_qt import run_node_editor_app

    run_node_editor_app()


if __name__ == "__main__":
    main()
