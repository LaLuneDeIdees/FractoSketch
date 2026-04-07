# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

"""Панель параметров узла на виджетах Qt (поля, ползунки, флажки, списки)."""
from __future__ import annotations

import numbers
from typing import Any, Dict, List, Optional

import numpy as np

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QColorDialog,
    QDoubleSpinBox,
    QFrame,
    QApplication,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
    QFileDialog,
)

from nodes.node import Node

from i18n import graph_node_display_title, tr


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


class ParamsPanelQt(QWidget):
    """Редактор параметров выбранного узла; при смене узла форма пересобирается."""

    param_about_to_change = Signal()
    param_changed = Signal()
    preview_pick_requested = Signal(str, str, bool)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._node: Optional[Node] = None
        self._node_id: Optional[str] = None
        self._blocking = False
        self._editors: Dict[str, QWidget] = {}
        self._preview_pick_target: Optional[tuple[str, str]] = None
        self._preview_pick_buttons: Dict[tuple[str, str], QPushButton] = {}

        root = QVBoxLayout(self)
        self._title = QLabel(tr("params_title"))
        self._title.setStyleSheet("font-weight: bold;")
        root.addWidget(self._title)
        self._subtitle = QLabel(tr("params_select_node"))
        self._subtitle.setStyleSheet("color: palette(mid);")
        root.addWidget(self._subtitle)
        self._hint = QLabel("")
        self._hint.setWordWrap(True)
        self._hint.setStyleSheet("color: palette(mid); font-size: small;")
        root.addWidget(self._hint)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._inner = QWidget()
        self._form = QFormLayout(self._inner)
        self._form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self._scroll.setWidget(self._inner)
        root.addWidget(self._scroll, 1)

    def apply_i18n(self) -> None:
        self._title.setText(tr("params_title"))
        if self._node is None:
            self._subtitle.setText(tr("params_select_node"))
            return
        # Пересобираем форму для обновления подписей параметров и текстов виджетов.
        node = self._node
        self._node_id = None
        self.set_node(node)

    def current_node(self) -> Optional[Node]:
        return self._node

    def set_node(self, node: Optional[Node]) -> None:
        if node is None:
            if self._node is None:
                return
        elif self._node_id == node.id and self._node is node:
            return
        self._clear_form()
        self._node = node
        self._editors.clear()
        self._preview_pick_target = None
        self._preview_pick_buttons.clear()
        if node is None:
            self._node_id = None
            self._subtitle.setText(tr("params_select_node"))
            self._hint.clear()
            return
        self._node_id = node.id
        self._subtitle.setText(f"{graph_node_display_title(node)} · {node.id}")
        hint = node.get_editor_hint()
        self._hint.setText(hint or "")
        params = node.get_all_params()
        for key in sorted(params.keys()):
            label_text = node.get_param_display_name(key) or key
            lab = QLabel(f"{label_text}:")
            w = self._make_row_widget(node, key)
            self._form.addRow(lab, w)
            self._editors[key] = w

    def _clear_form(self) -> None:
        while self._form.rowCount() > 0:
            self._form.removeRow(0)

    def _emit_changed(self) -> None:
        if not self._blocking:
            self.param_changed.emit()

    def _emit_about_to_change(self) -> None:
        if not self._blocking:
            self.param_about_to_change.emit()

    def _make_row_widget(self, node: Node, key: str) -> QWidget:
        choices = node.get_param_choices(key)
        if choices is not None:
            return self._make_combo(node, key, choices)
        widget_kind = node.get_param_row_widget(key)
        if widget_kind == "rgb":
            return self._make_rgb_row(node, key)
        if widget_kind == "slider":
            return self._make_slider_row(node, key)
        if widget_kind == "file_path":
            return self._make_file_path_row(node, key)
        val = node.get_param(key)
        typ = _infer_type(val)
        if typ is bool:
            return self._make_bool(node, key)
        if typ is int:
            return self._make_int_spin(node, key)
        if typ is float:
            return self._make_double_spin(node, key)
        if typ is tuple:
            return self._make_tuple_line(node, key)
        return self._make_line(node, key)

    def _make_bool(self, node: Node, key: str) -> QCheckBox:
        cb = QCheckBox()
        cb.setChecked(bool(node.get_param(key, False)))

        def on_toggled(c: bool) -> None:
            if self._blocking:
                return
            self._emit_about_to_change()
            node.set_param(key, c)
            self._emit_changed()

        cb.toggled.connect(on_toggled)
        return cb

    def _make_combo(self, node: Node, key: str, choices: List[Any]) -> QComboBox:
        combo = QComboBox()
        index_map: List[Any] = []
        for c in choices:
            if isinstance(c, tuple) and len(c) == 2:
                index_map.append(c[0])
                combo.addItem(str(c[1]), userData=c[0])
            else:
                index_map.append(c)
                combo.addItem(str(c), userData=c)
        cur = node.get_param(key)
        for i in range(combo.count()):
            if combo.itemData(i) == cur:
                combo.setCurrentIndex(i)
                break

        def on_change(_: int) -> None:
            if self._blocking:
                return
            self._emit_about_to_change()
            node.set_param(key, combo.currentData())
            self._emit_changed()

        combo.currentIndexChanged.connect(on_change)
        return combo

    def _make_slider_row(self, node: Node, key: str) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        rng = node.get_param_slider_range(key) or (0.0, 1.0)
        lo, hi = float(rng[0]), float(rng[1])
        sl = QSlider(Qt.Orientation.Horizontal)
        sp = QDoubleSpinBox()
        sp.setDecimals(5)
        sp.setRange(min(lo, hi), max(lo, hi))
        wide = max(abs(lo), abs(hi), 1.0) * 2
        sp.setMinimum(-wide)
        sp.setMaximum(wide)
        try:
            fv = float(node.get_param(key))
        except (TypeError, ValueError):
            fv = lo
        sp.setValue(fv)
        span = hi - lo
        if span <= 1e-15:
            span = 1.0
        sl.setRange(0, 10000)

        def fv_to_slider(v: float) -> int:
            t = (float(np.clip(v, lo, hi)) - lo) / span
            return int(round(t * 10000))

        def slider_to_fv(t: int) -> float:
            return lo + (t / 10000.0) * span

        sl.setValue(fv_to_slider(fv))

        def from_slider(v: int) -> None:
            if self._blocking:
                return
            x = slider_to_fv(v)
            self._blocking = True
            sp.setValue(x)
            self._blocking = False
            self._emit_about_to_change()
            node.set_param(key, x)
            self._emit_changed()

        def from_spin(x: float) -> None:
            if self._blocking:
                return
            self._blocking = True
            sl.setValue(fv_to_slider(x))
            self._blocking = False
            self._emit_about_to_change()
            node.set_param(key, x)
            self._emit_changed()

        sl.valueChanged.connect(from_slider)
        sp.valueChanged.connect(from_spin)
        h.addWidget(sl, 1)
        h.addWidget(sp)
        return w

    def _make_rgb_row(self, node: Node, key: str) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        cur = node.get_param(key)
        if not isinstance(cur, (tuple, list)) or len(cur) != 3:
            cur = (0, 0, 0)
        spins: List[QSpinBox] = []
        preview = QFrame()
        preview.setFixedSize(28, 20)
        preview.setFrameShape(QFrame.Shape.StyledPanel)
        preview.setFrameShadow(QFrame.Shadow.Sunken)
        pick_btn = QPushButton(tr("params_color_button"))
        pick_btn.setToolTip(tr("params_choose_color_tooltip"))
        eye_btn = QPushButton(tr("params_eyedropper_button"))
        eye_btn.setCheckable(True)
        eye_btn.setToolTip(tr("params_pick_from_preview_tooltip"))
        hex_edit = QLineEdit()
        hex_edit.setMaxLength(7)
        hex_edit.setFixedWidth(80)
        hex_edit.setPlaceholderText("#RRGGBB")

        def current_rgb_tuple() -> tuple[int, int, int]:
            return (
                int(spins[0].value()),
                int(spins[1].value()),
                int(spins[2].value()),
            )

        def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
            r, g, b = [int(np.clip(x, 0, 255)) for x in rgb]
            return f"#{r:02X}{g:02X}{b:02X}"

        def parse_hex_color(s: str) -> Optional[tuple[int, int, int]]:
            t = s.strip()
            if t.startswith("#"):
                t = t[1:]
            if len(t) != 6:
                return None
            try:
                return (int(t[0:2], 16), int(t[2:4], 16), int(t[4:6], 16))
            except ValueError:
                return None

        def set_preview_color(rgb: tuple[int, int, int]) -> None:
            self._set_rgb_preview(preview, rgb)

        def apply_rgb() -> None:
            if self._blocking:
                return
            rgb = current_rgb_tuple()
            set_preview_color(rgb)
            self._blocking = True
            hex_edit.setText(rgb_to_hex(rgb))
            self._blocking = False
            self._emit_about_to_change()
            node.set_param(key, rgb)
            self._emit_changed()

        def apply_hex_from_edit() -> None:
            if self._blocking:
                return
            parsed = parse_hex_color(hex_edit.text())
            if parsed is None:
                self._blocking = True
                hex_edit.setText(rgb_to_hex(current_rgb_tuple()))
                self._blocking = False
                return
            self._blocking = True
            spins[0].setValue(parsed[0])
            spins[1].setValue(parsed[1])
            spins[2].setValue(parsed[2])
            self._blocking = False
            apply_rgb()

        def choose_color() -> None:
            if len(spins) != 3:
                return
            r, g, b = current_rgb_tuple()
            color = QColorDialog.getColor(QColor(r, g, b), self, tr("params_choose_color_dialog_title"))
            if not color.isValid():
                return
            self._blocking = True
            spins[0].setValue(color.red())
            spins[1].setValue(color.green())
            spins[2].setValue(color.blue())
            self._blocking = False
            apply_rgb()

        def on_eyedropper_toggled(on: bool) -> None:
            nid = str(node.id)
            tgt = (nid, key)
            if on:
                prev = self._preview_pick_target
                if prev is not None and prev != tgt:
                    btn_prev = self._preview_pick_buttons.get(prev)
                    if btn_prev is not None:
                        btn_prev.blockSignals(True)
                        btn_prev.setChecked(False)
                        btn_prev.blockSignals(False)
                self._preview_pick_target = tgt
            elif self._preview_pick_target == tgt:
                self._preview_pick_target = None
            self.preview_pick_requested.emit(nid, key, bool(on))

        for i in range(3):
            sp = QSpinBox()
            sp.setRange(0, 255)
            sp.setValue(int(np.clip(int(cur[i]), 0, 255)))
            sp.valueChanged.connect(lambda _v, _i=i: apply_rgb())
            spins.append(sp)
            lab = QLabel(("R", "G", "B")[i])
            h.addWidget(lab)
            h.addWidget(sp)
        h.addWidget(preview)
        h.addWidget(hex_edit)
        h.addWidget(pick_btn)
        h.addWidget(eye_btn)
        self._preview_pick_buttons[(str(node.id), key)] = eye_btn
        pick_btn.clicked.connect(choose_color)
        eye_btn.toggled.connect(on_eyedropper_toggled)
        hex_edit.editingFinished.connect(apply_hex_from_edit)
        self._blocking = True
        hex_edit.setText(rgb_to_hex(current_rgb_tuple()))
        self._blocking = False
        set_preview_color(current_rgb_tuple())
        return w

    def apply_picked_preview_color(self, node_id: str, key: str, rgb: tuple[int, int, int]) -> bool:
        node = self._node
        if node is None or str(node.id) != str(node_id):
            return False
        rv = (
            int(np.clip(int(rgb[0]), 0, 255)),
            int(np.clip(int(rgb[1]), 0, 255)),
            int(np.clip(int(rgb[2]), 0, 255)),
        )
        self._emit_about_to_change()
        node.set_param(key, rv)
        self._emit_changed()
        self.sync_from_node()
        btn = self._preview_pick_buttons.get((str(node_id), key))
        if btn is not None:
            btn.blockSignals(True)
            btn.setChecked(False)
            btn.blockSignals(False)
        self._preview_pick_target = None
        return True

    def cancel_preview_pick(self) -> None:
        tgt = self._preview_pick_target
        if tgt is None:
            return
        btn = self._preview_pick_buttons.get(tgt)
        if btn is not None:
            btn.blockSignals(True)
            btn.setChecked(False)
            btn.blockSignals(False)
        self._preview_pick_target = None

    def _set_rgb_preview(self, preview: QFrame, rgb: tuple[int, int, int]) -> None:
        r, g, b = [int(np.clip(x, 0, 255)) for x in rgb]
        preview.setStyleSheet(
            f"background-color: rgb({r}, {g}, {b}); border: 1px solid palette(mid);"
        )

    def _make_int_spin(self, node: Node, key: str) -> QSpinBox:
        sp = QSpinBox()
        sp.setRange(-2_000_000_000, 2_000_000_000)
        try:
            sp.setValue(int(node.get_param(key)))
        except (TypeError, ValueError):
            sp.setValue(0)

        def on_change(v: int) -> None:
            if self._blocking:
                return
            self._emit_about_to_change()
            node.set_param(key, v)
            self._emit_changed()

        sp.valueChanged.connect(on_change)
        return sp

    def _make_double_spin(self, node: Node, key: str) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setDecimals(8)
        sp.setRange(-1e12, 1e12)
        try:
            sp.setValue(float(node.get_param(key)))
        except (TypeError, ValueError):
            sp.setValue(0.0)

        def on_change(x: float) -> None:
            if self._blocking:
                return
            self._emit_about_to_change()
            node.set_param(key, x)
            self._emit_changed()

        sp.valueChanged.connect(on_change)
        return sp

    def _make_line(self, node: Node, key: str) -> QLineEdit:
        le = QLineEdit(str(node.get_param(key, "")))

        def commit() -> None:
            if self._blocking:
                return
            self._emit_about_to_change()
            node.set_param(key, le.text())
            self._emit_changed()

        le.editingFinished.connect(commit)
        return le

    def _make_file_path_row(self, node: Node, key: str) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        le = QLineEdit(str(node.get_param(key, "")))
        btn = QPushButton("...")
        btn.setFixedWidth(32)
        btn.setToolTip(tr("params_choose_file_tooltip"))

        def commit() -> None:
            if self._blocking:
                return
            self._emit_about_to_change()
            node.set_param(key, le.text())
            self._emit_changed()

        def choose_file() -> None:
            cur = str(node.get_param(key, ""))
            path, _ = QFileDialog.getSaveFileName(
                self,
                tr("params_choose_file_title"),
                cur,
                tr("params_choose_file_filter"),
            )
            if not path:
                return
            self._blocking = True
            le.setText(path)
            self._blocking = False
            self._emit_about_to_change()
            node.set_param(key, path)
            self._emit_changed()

        le.editingFinished.connect(commit)
        btn.clicked.connect(choose_file)
        h.addWidget(le, 1)
        h.addWidget(btn)
        return w

    def _make_tuple_line(self, node: Node, key: str) -> QLineEdit:
        v = node.get_param(key)
        if isinstance(v, tuple):
            s = ", ".join(str(x) for x in v)
        else:
            s = str(v)
        le = QLineEdit(s)

        def commit() -> None:
            if self._blocking:
                return
            parts = [p.strip() for p in le.text().split(",") if p.strip() != ""]
            try:
                self._emit_about_to_change()
                if len(parts) == 2:
                    node.set_param(key, (float(parts[0]), float(parts[1])))
                elif len(parts) == 3:
                    node.set_param(
                        key,
                        (float(parts[0]), float(parts[1]), float(parts[2])),
                    )
                else:
                    return
            except (ValueError, TypeError):
                return
            self._emit_changed()

        le.editingFinished.connect(commit)
        return le

    def sync_from_node(self) -> None:
        """Подтянуть значения с узла без пересборки (движок мог обновить параметры)."""
        node = self._node
        if node is None or node.id != self._node_id:
            return
        self._blocking = True
        try:
            fw = QApplication.focusWidget()
            for key, w in self._editors.items():
                if key not in node.get_all_params():
                    continue
                # Не перетираем виджет, который сейчас редактируется (актуально для текстовых/числовых полей).
                # Для QCheckBox это ограничение не нужно: чекбокс не имеет "промежуточного набора",
                # и его часто меняет сам узел (например авто-сброс one-shot флагов).
                if fw is not None and not isinstance(w, QCheckBox) and (w is fw or w.isAncestorOf(fw)):
                    # Пропускаем авто-обновление только при активном редактировании текстовых/числовых полей.
                    # Для кнопок (например "Пипетка") строку нужно обновлять сразу.
                    if isinstance(
                        fw,
                        (QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox),
                    ):
                        continue
                val = node.get_param(key)
                if isinstance(w, QCheckBox):
                    w.setChecked(bool(val))
                elif isinstance(w, QComboBox):
                    for i in range(w.count()):
                        if w.itemData(i) == val:
                            w.setCurrentIndex(i)
                            break
                elif isinstance(w, QLineEdit):
                    if isinstance(val, tuple):
                        w.setText(", ".join(str(x) for x in val))
                    else:
                        w.setText(str(val))
                elif isinstance(w, QDoubleSpinBox):
                    try:
                        w.setValue(float(val))
                    except (TypeError, ValueError):
                        pass
                elif isinstance(w, QSpinBox):
                    try:
                        w.setValue(int(val))
                    except (TypeError, ValueError):
                        pass
                elif isinstance(w, QWidget) and w.layout() is not None:
                    lay = w.layout()
                    sl: Optional[QSlider] = None
                    sp: Optional[QDoubleSpinBox] = None
                    for i in range(lay.count()):
                        it = lay.itemAt(i)
                        if it and it.widget():
                            ch = it.widget()
                            if isinstance(ch, QSlider):
                                sl = ch
                            elif isinstance(ch, QDoubleSpinBox):
                                sp = ch
                    if sl is not None and sp is not None:
                        rng = node.get_param_slider_range(key) or (0.0, 1.0)
                        lo, hi = float(rng[0]), float(rng[1])
                        span = hi - lo if abs(hi - lo) > 1e-15 else 1.0
                        try:
                            fv = float(val)
                            fv = float(np.clip(fv, min(lo, hi), max(lo, hi)))
                            t = int(round((fv - lo) / span * 10000))
                            sp.blockSignals(True)
                            sl.blockSignals(True)
                            sp.setValue(fv)
                            sl.setValue(t)
                            sp.blockSignals(False)
                            sl.blockSignals(False)
                        except (TypeError, ValueError):
                            pass
                    rgb_spins: List[QSpinBox] = []
                    rgb_preview: Optional[QFrame] = None
                    rgb_hex: Optional[QLineEdit] = None
                    for i in range(lay.count()):
                        it = lay.itemAt(i)
                        if it and it.widget():
                            if isinstance(it.widget(), QSpinBox):
                                rgb_spins.append(it.widget())
                            elif isinstance(it.widget(), QFrame):
                                rgb_preview = it.widget()
                            elif isinstance(it.widget(), QLineEdit):
                                rgb_hex = it.widget()
                    if len(rgb_spins) == 3 and isinstance(val, (tuple, list)) and len(val) == 3:
                        for i, sp in enumerate(rgb_spins):
                            sp.setValue(int(val[i]))
                        if rgb_preview is not None:
                            self._set_rgb_preview(
                                rgb_preview,
                                (int(val[0]), int(val[1]), int(val[2])),
                            )
                        if rgb_hex is not None:
                            r = int(np.clip(int(val[0]), 0, 255))
                            g = int(np.clip(int(val[1]), 0, 255))
                            b = int(np.clip(int(val[2]), 0, 255))
                            rgb_hex.setText(f"#{r:02X}{g:02X}{b:02X}")
        finally:
            self._blocking = False