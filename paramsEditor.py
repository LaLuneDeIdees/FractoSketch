# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

"""
Панель редактирования параметров выбранного узла (Node).
Буфер numpy (W,H,3), PIL; ввод обрабатывается из Qt (см. try_* методы).
"""
from __future__ import annotations

import numbers
import textwrap
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent

from nodes.node import Node
from ui_geometry import Rect

# Импорт из редактора графа (общие утилиты)
from nodeEditorAi import EditorFontConfig, _load_pil_font, draw_numpy_with_pil

ROW_H = 26
HEADER_H_BASE = 52
PADDING = 10
LABEL_COL_W = 132
VALUE_LEFT = PADDING + LABEL_COL_W
SLIDER_VALUE_W = 56


def _value_to_str(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, tuple):
        return ", ".join(str(x) for x in v)
    return str(v)


def _infer_type(v: Any) -> Any:
    if isinstance(v, bool):
        return bool
    if isinstance(v, tuple):
        return tuple
    if isinstance(v, numbers.Integral) and not isinstance(v, bool):
        return int
    if isinstance(v, numbers.Real) and not isinstance(v, bool):
        return float
    return str


def _parse_and_set(node: Node, key: str, s: str, typ: Any) -> bool:
    s = s.strip()
    try:
        if typ is bool:
            v = s.lower() in ("1", "true", "yes", "on", "да")
            node.set_param(key, v)
            return True
        if typ is int:
            node.set_param(key, int(s, 10))
            return True
        if typ is float:
            node.set_param(key, float(s))
            return True
        if typ is tuple:
            parts = [p.strip() for p in s.split(",") if p.strip() != ""]
            if len(parts) == 2:
                node.set_param(key, (float(parts[0]), float(parts[1])))
                return True
            if len(parts) == 3:
                node.set_param(key, (float(parts[0]), float(parts[1]), float(parts[2])))
                return True
            return False
        node.set_param(key, s)
        return True
    except (ValueError, TypeError, OverflowError):
        return False


class ParamsEditor:
    """
    Панель параметров узла: при вызове set_node загружает get_all_params(),
    при редактировании строки и подтверждении вызывает set_param.
    """

    def __init__(
        self,
        viewport: Tuple[int, int, int, int],
        font: Optional[EditorFontConfig] = None,
    ) -> None:
        self.vp_x, self.vp_y, self.view_w, self.view_h = viewport
        if self.view_w < 1 or self.view_h < 1:
            raise ValueError("viewport width/height must be positive")
        self.font_config = font or EditorFontConfig()
        self._pil_font = _load_pil_font(self.font_config)
        self.lock = threading.Lock()

        self._node: Optional[Node] = None
        self._node_id: Optional[str] = None
        self._rows: List[str] = []
        self._types: Dict[str, Any] = {}
        self._edit: Dict[str, str] = {}
        self._scroll = 0
        self._focused_key: Optional[str] = None
        self._mouse: Tuple[int, int] = (0, 0)
        self._bool_menu_key: Optional[str] = None
        self._bool_menu_rect: Optional[Rect] = None
        self._bool_menu_items: List[Tuple[Rect, bool]] = []
        self._choice_menu_key: Optional[str] = None
        self._choice_menu_rect: Optional[Rect] = None
        self._choice_menu_items: List[Tuple[Rect, Any, str]] = []
        self._color_popup_key: Optional[str] = None
        self._color_popup_rect: Optional[Rect] = None
        self._color_slider_drag: Optional[int] = None
        self._slider_drag_key: Optional[str] = None

    def _close_color_popup(self) -> None:
        self._color_popup_key = None
        self._color_popup_rect = None
        self._color_slider_drag = None

    def _header_height(self) -> int:
        """Высота шапки: заголовок + опционально строки подсказки get_editor_hint()."""
        base = HEADER_H_BASE
        with self.lock:
            node = self._node
        if node is None:
            return base
        hint = node.get_editor_hint()
        if not hint:
            return base
        lines = textwrap.wrap(hint, width=54)
        return max(base, 44 + len(lines) * 13 + 8)

    def global_to_local(self, sx: float, sy: float) -> Tuple[float, float]:
        return sx - self.vp_x, sy - self.vp_y

    def set_viewport(self, viewport: Tuple[int, int, int, int]) -> None:
        vx, vy, vw, vh = viewport
        self.vp_x = int(vx)
        self.vp_y = int(vy)
        self.view_w = max(1, int(vw))
        self.view_h = max(1, int(vh))
        self._scroll = int(np.clip(self._scroll, 0, self._max_scroll()))

    def contains_screen(self, screen_pos: Tuple[int, int]) -> bool:
        sx, sy = screen_pos
        return (
            self.vp_x <= sx < self.vp_x + self.view_w
            and self.vp_y <= sy < self.vp_y + self.view_h
        )

    def set_node(self, node: Optional[Node]) -> None:
        """Привязать узел; при смене id перезагрузить поля из узла."""
        with self.lock:
            if node is None:
                self._close_color_popup()
                self._slider_drag_key = None
                self._node = None
                self._node_id = None
                self._rows = []
                self._types = {}
                self._edit = {}
                self._focused_key = None
                self._scroll = 0
                return
            if self._node_id == node.id and self._node is node:
                return
            self._close_color_popup()
            self._slider_drag_key = None
            self._node = node
            self._node_id = node.id
            self._focused_key = None
            self._scroll = 0
            params = node.get_all_params()
            self._rows = sorted(params.keys())
            self._types = {k: _infer_type(params[k]) for k in self._rows}
            self._edit = {k: _value_to_str(params[k]) for k in self._rows}

    def refresh_from_node(self) -> None:
        """Подтянуть значения из текущего узла (если менялись извне)."""
        with self.lock:
            node = self._node
            if node is None:
                return
            params = node.get_all_params()
            for k in self._rows:
                if k in params and k != self._focused_key:
                    self._edit[k] = _value_to_str(params[k])

    def _content_height(self) -> int:
        return self._header_height() + len(self._rows) * ROW_H + PADDING

    def _max_scroll(self) -> int:
        return max(0, self._content_height() - self.view_h + PADDING)

    def _row_key_at(self, ly: float) -> Optional[str]:
        """ly — локальная y; какой ключ строки (если есть)."""
        inner = ly + self._scroll - self._header_height()
        if inner < 0:
            return None
        idx = int(inner // ROW_H)
        if 0 <= idx < len(self._rows):
            return self._rows[idx]
        return None

    def _value_text_rect_for_key(self, key: str) -> Optional[Rect]:
        if key not in self._rows:
            return None
        try:
            idx = self._rows.index(key)
        except ValueError:
            return None
        hdr = self._header_height()
        ry = hdr - self._scroll + idx * ROW_H
        ry2 = ry + ROW_H - 2
        vx0 = min(VALUE_LEFT, self.view_w - PADDING - 8)
        with self.lock:
            node = self._node
        if node is not None and node.get_param_row_widget(key) == "rgb":
            vx0 = vx0 + 26
        rect = Rect(
            int(vx0),
            int(ry + 2),
            int(max(8, self.view_w - PADDING - 4 - vx0)),
            int(max(8, ry2 - 2 - (ry + 2))),
        )
        return rect

    def _slider_track_rect_for_key(self, key: str) -> Optional[Rect]:
        if key not in self._rows:
            return None
        try:
            idx = self._rows.index(key)
        except ValueError:
            return None
        hdr = self._header_height()
        ry = hdr - self._scroll + idx * ROW_H
        vx0 = float(min(VALUE_LEFT, self.view_w - PADDING - 8))
        with self.lock:
            node = self._node
        if node is not None and node.get_param_row_widget(key) == "rgb":
            vx0 += 26.0
        tx_right = float(self.view_w - PADDING - 4 - SLIDER_VALUE_W)
        track_x0 = int(vx0)
        track_x1 = int(max(track_x0 + 24, tx_right - 6))
        track_y0 = int(ry + 5)
        track_y1 = int(ry + 17)
        return Rect(track_x0, track_y0, max(1, track_x1 - track_x0), max(1, track_y1 - track_y0))

    def _slider_set_value_from_x(self, key: str, lx: float) -> None:
        with self.lock:
            node = self._node
        if node is None:
            return
        rng = node.get_param_slider_range(key)
        if rng is None:
            return
        lo, hi = float(rng[0]), float(rng[1])
        tr = self._slider_track_rect_for_key(key)
        if tr is None or tr.w <= 0:
            return
        t = (lx - tr.x) / float(tr.w)
        t = float(np.clip(t, 0.0, 1.0))
        val = lo + t * (hi - lo)
        node.set_param(key, val)
        with self.lock:
            self._edit[key] = _value_to_str(node.get_param(key))

    def _rgb_swatch_rect_for_key(self, key: str) -> Optional[Rect]:
        if key not in self._rows:
            return None
        with self.lock:
            node = self._node
        if node is None or node.get_param_row_widget(key) != "rgb":
            return None
        try:
            idx = self._rows.index(key)
        except ValueError:
            return None
        hdr = self._header_height()
        ry = hdr - self._scroll + idx * ROW_H
        vx0 = min(VALUE_LEFT, self.view_w - PADDING - 8)
        return Rect(int(vx0), int(ry + 4), 22, 16)

    def _value_rect_for_key(self, key: str) -> Optional[Rect]:
        return self._value_text_rect_for_key(key)

    def _open_color_popup(self, key: str) -> None:
        sw = self._rgb_swatch_rect_for_key(key)
        if sw is None:
            return
        pw, ph = min(220, self.view_w - 8), 104
        x = int(np.clip(sw.x - 4, 4, self.view_w - pw - 4))
        y = sw.bottom + 4
        if y + ph > self.view_h - PADDING:
            y = max(self._header_height(), sw.y - ph - 4)
        self._color_popup_key = key
        self._color_popup_rect = Rect(x, y, pw, ph)

    def _color_channel_row_at_local_y(self, popup: Rect, ly: float) -> Optional[int]:
        inner_top = popup.y + 8
        for ch in range(3):
            y0 = inner_top + ch * 28
            if y0 <= ly < y0 + 22:
                return ch
        return None

    def _color_set_channel_from_x(self, popup: Rect, lx: float, channel: int) -> None:
        x0 = float(popup.x + 8)
        x1 = float(popup.right - 8)
        t = (lx - x0) / max(1.0, (x1 - x0))
        v = int(np.clip(round(t * 255.0), 0, 255))
        with self.lock:
            node = self._node
            key = self._color_popup_key
        if node is None or key is None:
            return
        cur = node.get_param(key)
        if not isinstance(cur, (tuple, list)) or len(cur) != 3:
            return
        L = [float(cur[0]), float(cur[1]), float(cur[2])]
        L[channel] = float(v)
        node.set_param(key, (L[0], L[1], L[2]))
        with self.lock:
            self._edit[key] = _value_to_str(node.get_param(key))

    def _open_bool_menu(self, key: str) -> None:
        val_rect = self._value_rect_for_key(key)
        if val_rect is None:
            return
        menu_w = max(84, val_rect.w)
        row_h = max(20, ROW_H - 4)
        menu_h = row_h * 2 + 4
        x = val_rect.x
        y = val_rect.bottom + 2
        if y + menu_h > self.view_h - PADDING:
            y = max(self._header_height(), val_rect.y - menu_h - 2)
        self._bool_menu_key = key
        self._bool_menu_rect = Rect(int(x), int(y), int(menu_w), int(menu_h))
        self._bool_menu_items = [
            (Rect(int(x + 2), int(y + 2), int(menu_w - 4), int(row_h)), True),
            (
                Rect(int(x + 2), int(y + 2 + row_h), int(menu_w - 4), int(row_h)),
                False,
            ),
        ]

    def _close_bool_menu(self) -> None:
        self._bool_menu_key = None
        self._bool_menu_rect = None
        self._bool_menu_items = []

    def _close_choice_menu(self) -> None:
        self._choice_menu_key = None
        self._choice_menu_rect = None
        self._choice_menu_items = []

    def _open_choice_menu(self, key: str, choices: List[Any]) -> None:
        val_rect = self._value_rect_for_key(key)
        if val_rect is None:
            return

        norm: List[Tuple[Any, str]] = []
        for c in choices:
            if isinstance(c, tuple) and len(c) == 2:
                v, lbl = c[0], str(c[1])
                norm.append((v, lbl))
            else:
                norm.append((c, str(c)))

        menu_w = max(120, val_rect.w)
        row_h = max(20, ROW_H - 6)
        menu_h = row_h * len(norm) + 4
        x = val_rect.x
        y = val_rect.bottom + 2
        if y + menu_h > self.view_h - PADDING:
            y = max(self._header_height(), val_rect.y - menu_h - 2)

        self._choice_menu_key = key
        self._choice_menu_rect = Rect(int(x), int(y), int(menu_w), int(menu_h))
        self._choice_menu_items = []
        for i, (val, lbl) in enumerate(norm):
            r = Rect(
                int(x + 2),
                int(y + 2 + i * row_h),
                int(menu_w - 4),
                int(row_h),
            )
            self._choice_menu_items.append((r, val, lbl))

    def _commit_focus(self) -> None:
        with self.lock:
            node = self._node
            key = self._focused_key
            if node is None or key is None:
                return
            s = self._edit.get(key, "")
            typ = self._types.get(key, str)
            ok = _parse_and_set(node, key, s, typ)
            if ok:
                self._edit[key] = _value_to_str(node.get_param(key))

    def try_wheel(self, wheel_steps: int, mouse_xy: Tuple[int, int]) -> bool:
        """wheel_steps: знак и величина как у pygame mousewheel (обычно ±1 за щелчок)."""
        if wheel_steps == 0:
            return False
        if self.contains_screen(mouse_xy):
            self._scroll = int(
                np.clip(
                    self._scroll - wheel_steps * ROW_H // 2,
                    0,
                    self._max_scroll(),
                )
            )
            return True
        return False

    def try_mouse_move(
        self, mouse_xy: Tuple[int, int], left_pressed: bool
    ) -> bool:
        lx, ly = self.global_to_local(float(mouse_xy[0]), float(mouse_xy[1]))
        self._mouse = (int(lx), int(ly))
        if (
            self._color_slider_drag is not None
            and self._color_popup_rect is not None
            and left_pressed
        ):
            self._color_set_channel_from_x(
                self._color_popup_rect, lx, self._color_slider_drag
            )
            return True
        if self._slider_drag_key is not None and left_pressed:
            self._slider_set_value_from_x(self._slider_drag_key, lx)
            return True
        return False

    def try_mouse_release_left(self) -> None:
        self._color_slider_drag = None
        self._slider_drag_key = None

    def try_mouse_press_left(self, mouse_xy: Tuple[int, int]) -> bool:
        if not self.contains_screen(mouse_xy):
            self._close_bool_menu()
            self._close_choice_menu()
            self._close_color_popup()
            return False
        lx, ly = self.global_to_local(float(mouse_xy[0]), float(mouse_xy[1]))
        self._mouse = (int(lx), int(ly))
        if self._choice_menu_rect is not None and self._choice_menu_key is not None:
            for rect, val, _lbl in self._choice_menu_items:
                if rect.collidepoint(int(lx), int(ly)):
                    if self._node is not None:
                        self._node.set_param(self._choice_menu_key, val)
                        self._edit[self._choice_menu_key] = _value_to_str(
                            self._node.get_param(self._choice_menu_key)
                        )
                    break
            self._close_choice_menu()
            self._close_bool_menu()
            return True
        if self._bool_menu_rect is not None:
            for rect, bval in self._bool_menu_items:
                if rect.collidepoint(int(lx), int(ly)):
                    key = self._bool_menu_key
                    if self._node is not None and key is not None:
                        self._node.set_param(key, bval)
                        self._edit[key] = _value_to_str(self._node.get_param(key))
                    break
            self._close_bool_menu()
            return True
        if self._color_popup_rect is not None and self._color_popup_key is not None:
            pr = self._color_popup_rect
            if pr.collidepoint(lx, ly):
                ch = self._color_channel_row_at_local_y(pr, ly)
                if ch is not None:
                    self._color_slider_drag = ch
                    self._color_set_channel_from_x(pr, lx, ch)
                return True
            self._close_color_popup()
        if ly < self._header_height():
            return True
        key = self._row_key_at(ly)
        if key is None:
            self._close_bool_menu()
            self._close_choice_menu()
            return True
        node = self._node
        if node is not None and node.get_param_row_widget(key) == "rgb":
            sw = self._rgb_swatch_rect_for_key(key)
            if sw is not None and sw.collidepoint(lx, ly):
                self._commit_focus()
                self._focused_key = None
                self._close_bool_menu()
                self._close_choice_menu()
                self._open_color_popup(key)
                return True
        if node is not None and node.get_param_row_widget(key) == "slider":
            self._commit_focus()
            tr = self._slider_track_rect_for_key(key)
            if tr is not None and tr.collidepoint(lx, ly):
                self._slider_drag_key = key
                self._slider_set_value_from_x(key, lx)
            self._focused_key = None
            self._close_bool_menu()
            self._close_choice_menu()
            return True
        if key != self._focused_key:
            self._commit_focus()
        self._focused_key = key
        choices = node.get_param_choices(key) if node is not None else None
        if choices is not None:
            self._focused_key = None
            self._close_bool_menu()
            self._open_choice_menu(key, choices)
        else:
            typ = self._types.get(key, str)
            if typ is bool:
                self._open_bool_menu(key)
            else:
                self._close_bool_menu()
        return True

    def try_key_event(self, event: QKeyEvent) -> bool:
        if event.key() == Qt.Key.Key_Escape and self._color_popup_key is not None:
            self._close_color_popup()
            return True
        if self._focused_key is None or self._node is None:
            return False
        key = self._focused_key

        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._commit_focus()
            return True
        if event.key() == Qt.Key.Key_Escape:
            with self.lock:
                if self._node and key:
                    self._edit[key] = _value_to_str(self._node.get_param(key))
            self._focused_key = None
            self._close_bool_menu()
            self._close_choice_menu()
            return True
        if event.key() == Qt.Key.Key_Backspace:
            with self.lock:
                cur = self._edit.get(key, "")
                self._edit[key] = cur[:-1]
            return True
        if event.key() == Qt.Key.Key_Delete:
            with self.lock:
                cur = self._edit.get(key, "")
                self._edit[key] = cur[:-1]
            return True
        if event.key() == Qt.Key.Key_Tab:
            self._commit_focus()
            with self.lock:
                if not self._rows:
                    return True
                try:
                    i = self._rows.index(key)
                    nk = self._rows[(i + 1) % len(self._rows)]
                except ValueError:
                    nk = self._rows[0]
                self._focused_key = nk
            return True
        txt = event.text()
        if txt and txt.isprintable():
            with self.lock:
                cur = self._edit.get(key, "")
                self._edit[key] = cur + txt
            return True
        return False

    def wants_keyboard(self) -> bool:
        return self._focused_key is not None

    def render(self, img: np.ndarray) -> None:
        COL_BG = (46, 48, 56)
        COL_HDR = (56, 60, 74)
        COL_BORDER = (110, 118, 135)
        COL_TEXT = (230, 232, 240)
        COL_MUTED = (160, 165, 180)
        COL_ROW = (52, 54, 64)
        COL_ROW_HI = (68, 72, 88)
        COL_VALUE_BG = (38, 40, 48)
        vw, vh = self.view_w, self.view_h
        font = self._pil_font
        hdr = self._header_height()

        def draw(dr: Any, pil: Any) -> None:
            dr.rectangle([0, 0, vw - 1, vh - 1], fill=COL_BG, outline=COL_BORDER, width=2)
            dr.rectangle([0, 0, vw - 1, hdr - 1], fill=COL_HDR, outline=COL_BORDER)
            title = "Параметры"
            dr.text((PADDING, 10), title, fill=COL_TEXT, font=font)
            with self.lock:
                node = self._node
                rows = list(self._rows)
                edit = dict(self._edit)
                focus = self._focused_key
                scroll = self._scroll

            sub = "—"
            if node is not None:
                sub = f"{node.__class__.__name__} · {node.id}"
            dr.text((PADDING, 28), sub, fill=COL_MUTED, font=font)
            hy = 44
            if node is not None:
                hint = node.get_editor_hint()
                if hint:
                    for line in textwrap.wrap(hint, width=54):
                        dr.text((PADDING, hy), line, fill=COL_MUTED, font=font)
                        hy += 13

            if node is None:
                dr.text(
                    (PADDING, hdr + 12),
                    "Выберите узел на графе.",
                    fill=COL_MUTED,
                    font=font,
                )
                return
            if not rows:
                dr.text(
                    (PADDING, hdr + 12),
                    "Нет редактируемых параметров.",
                    fill=COL_MUTED,
                    font=font,
                )
                return

            clip_top = hdr
            clip_bot = vh - PADDING
            y0 = hdr - scroll
            max_scroll = max(0, hdr + len(rows) * ROW_H + PADDING - vh)
            for i, name in enumerate(rows):
                ry = y0 + i * ROW_H
                ry2 = ry + ROW_H - 2
                if ry2 < clip_top or ry > clip_bot:
                    continue
                sel = name == focus
                fill = COL_ROW_HI if sel else COL_ROW
                dr.rectangle(
                    [PADDING, ry, vw - PADDING, ry2],
                    fill=fill,
                    outline=COL_BORDER,
                    width=1,
                )
                label = name
                if node is not None:
                    dn = node.get_param_display_name(name)
                    if dn:
                        label = dn
                dr.text((PADDING + 2, ry + 4), label, fill=COL_TEXT, font=font)
                val = edit.get(name, "")
                vx0 = min(VALUE_LEFT, vw - PADDING - 8)
                widget = node.get_param_row_widget(name) if node is not None else None
                if widget == "rgb":
                    tc = (90, 90, 95)
                    if node is not None:
                        try:
                            t = node.get_param(name)
                            if isinstance(t, (tuple, list)) and len(t) == 3:
                                tc = (
                                    int(np.clip(int(t[0]), 0, 255)),
                                    int(np.clip(int(t[1]), 0, 255)),
                                    int(np.clip(int(t[2]), 0, 255)),
                                )
                        except Exception:
                            pass
                    dr.rectangle(
                        [vx0, ry + 4, vx0 + 22, ry + 4 + 16],
                        fill=tc,
                        outline=(80, 85, 100),
                    )
                    vx0 = vx0 + 26
                if widget == "slider":
                    tx_right = vw - PADDING - 4 - SLIDER_VALUE_W
                    track_x0 = int(vx0)
                    track_x1 = int(max(track_x0 + 24, tx_right - 6))
                    track_y0 = int(ry + 5)
                    track_y1 = int(ry + 17)
                    lo, hi = 0.0, 1.0
                    if node is not None:
                        rng = node.get_param_slider_range(name)
                        if rng is not None:
                            lo, hi = float(rng[0]), float(rng[1])
                    try:
                        fv = float(node.get_param(name)) if node is not None else lo
                    except Exception:
                        fv = lo
                    fv = float(np.clip(fv, lo, hi))
                    span = hi - lo
                    frac = (fv - lo) / span if span > 1e-12 else 0.0
                    dr.rectangle(
                        [track_x0, track_y0, track_x1, track_y1],
                        fill=(30, 32, 40),
                        outline=(70, 75, 90),
                    )
                    hx = track_x0 + (track_x1 - track_x0) * frac
                    dr.rectangle(
                        [hx - 2, track_y0 - 1, hx + 2, track_y1 + 1],
                        fill=(200, 205, 220),
                        outline=(100, 105, 120),
                    )
                    dr.text((int(tx_right) + 2, ry + 4), val, fill=COL_TEXT, font=font)
                else:
                    dr.rectangle(
                        [vx0, ry + 2, vw - PADDING - 4, ry2 - 2],
                        fill=COL_VALUE_BG,
                        outline=(80, 85, 100),
                    )
                    dr.text((vx0 + 4, ry + 4), val, fill=COL_TEXT, font=font)

            if (
                self._color_popup_rect is not None
                and self._color_popup_key is not None
                and node is not None
            ):
                pr = self._color_popup_rect
                dr.rectangle(
                    [pr.x, pr.y, pr.x + pr.w - 1, pr.y + pr.h - 1],
                    fill=(44, 46, 56),
                    outline=COL_BORDER,
                    width=1,
                )
                dr.text((pr.x + 8, pr.y + 6), "Цвет (0–255)", fill=COL_MUTED, font=font)
                ck = self._color_popup_key
                vals = [0, 0, 0]
                try:
                    cur = node.get_param(ck) if ck else None
                    if isinstance(cur, (tuple, list)) and len(cur) == 3:
                        vals = [
                            int(np.clip(float(cur[0]), 0, 255)),
                            int(np.clip(float(cur[1]), 0, 255)),
                            int(np.clip(float(cur[2]), 0, 255)),
                        ]
                except Exception:
                    pass
                labels_rgb = ("R", "G", "B")
                for ch in range(3):
                    y0 = pr.y + 26 + ch * 28
                    dr.text((pr.x + 8, y0 + 2), labels_rgb[ch], fill=COL_TEXT, font=font)
                    tx0 = pr.x + 28
                    tx1 = pr.x + pr.w - 8
                    dr.rectangle(
                        [tx0, y0 + 4, tx1, y0 + 16],
                        fill=(30, 32, 40),
                        outline=(70, 75, 90),
                    )
                    frac = vals[ch] / 255.0
                    hx = tx0 + (tx1 - tx0) * frac
                    dr.rectangle(
                        [hx - 2, y0 + 2, hx + 2, y0 + 18],
                        fill=(210, 212, 220),
                        outline=(120, 125, 140),
                    )

            # Выпадающий список true/false для bool-параметров.
            if self._bool_menu_rect is not None and self._bool_menu_key is not None:
                mr = self._bool_menu_rect
                dr.rectangle(
                    [mr.x, mr.y, mr.x + mr.w, mr.y + mr.h],
                    fill=(44, 46, 56),
                    outline=COL_BORDER,
                    width=1,
                )
                cur_val = False
                if node is not None:
                    try:
                        cur_val = bool(node.get_param(self._bool_menu_key, False))
                    except Exception:
                        cur_val = False
                mx, my = self._mouse
                for r, bval in self._bool_menu_items:
                    hover = r.collidepoint(mx, my)
                    fill = (86, 96, 124) if bval == cur_val else ((72, 78, 96) if hover else (56, 60, 74))
                    dr.rectangle(
                        [r.x, r.y, r.x + r.w, r.y + r.h],
                        fill=fill,
                        outline=(90, 96, 118),
                        width=1,
                    )
                    dr.text((r.x + 6, r.y + 3), "true" if bval else "false", fill=COL_TEXT, font=font)

            # Выпадающий список вариантов для параметров с get_param_choices().
            if self._choice_menu_rect is not None and self._choice_menu_key is not None:
                mr = self._choice_menu_rect
                dr.rectangle(
                    [mr.x, mr.y, mr.x + mr.w, mr.y + mr.h],
                    fill=(44, 46, 56),
                    outline=COL_BORDER,
                    width=1,
                )
                cur_val: Any = None
                if node is not None:
                    try:
                        cur_val = node.get_param(self._choice_menu_key)
                    except Exception:
                        cur_val = None
                mx, my = self._mouse
                for r, val, lbl in self._choice_menu_items:
                    hover = r.collidepoint(mx, my)
                    fill = (86, 96, 124) if val == cur_val else ((72, 78, 96) if hover else (56, 60, 74))
                    dr.rectangle(
                        [r.x, r.y, r.x + r.w, r.y + r.h],
                        fill=fill,
                        outline=(90, 96, 118),
                        width=1,
                    )
                    dr.text((r.x + 6, r.y + 3), lbl, fill=COL_TEXT, font=font)

            if max_scroll > 0:
                dr.text(
                    (vw - 100, vh - 18),
                    "колёсико — прокрутка",
                    fill=(120, 125, 140),
                    font=font,
                )

        draw_numpy_with_pil(img, draw)
