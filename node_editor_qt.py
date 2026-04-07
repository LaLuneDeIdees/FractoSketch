# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

"""
Редактор узлов: Qt меню, QSplitter, панель параметров на виджетах;
превью и граф — отрисовка в paintEvent (numpy → QImage).
"""
from __future__ import annotations

import os
import random
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QCloseEvent,
    QContextMenuEvent,
    QCursor,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPalette,
    QPen,
    QResizeEvent,
    QShortcut,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QColorDialog,
    QDialog,
    QDialogButtonBox,
    QInputDialog,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMenuBar,
    QMessageBox,
    QProgressDialog,
    QScrollArea,
    QSplitter,
    QSpinBox,
    QStatusBar,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from engine_subprocess import EngineSubprocess
from fractal_preview import (
    FractalPreviewPanel,
    ZOOM_STEP as PREVIEW_ZOOM_STEP,
    collect_preview_layers,
    decode_ipc_preview_layers,
)
from app_settings import (
    clear_recent_graph_paths,
    get_compute_device,
    get_ui_language,
    get_ui_theme,
    prune_missing_recent_graph_paths,
    set_compute_device,
    set_ui_language,
    set_ui_theme,
)
from i18n import tr
from graph_io import (
    clear_graph,
    import_graph_into_project,
    load_graph_from_path,
    load_graph_interactive,
    pick_import_graph_path,
    pick_load_graph_path,
    pick_save_graph_path,
    save_graph_to_path,
)
from nodeEditorAi import (
    EditorFontConfig,
    GRAPH_NOTE_DEFAULT_WIDTH,
    GRAPH_NOTE_TEXT_MAX,
    GRAPH_NOTE_WIDTH_MAX,
    GRAPH_NOTE_WIDTH_MIN,
    NodeGraphEditor,
    UndoScope,
    WIN_H,
    WIN_W,
    PREVIEW_PANEL_W,
    PARAM_PANEL_W,
)

# Частота перерисовки превью/графа и синхронизации полей (реже — меньше нагрузка на UI).
UI_REFRESH_HZ = 30
PARAM_SYNC_MS = 250


def _use_engine_subprocess() -> bool:
    v = os.environ.get("FRACTALPAINTER_ENGINE_SUBPROCESS", "0").strip().lower()
    return v in ("1", "true", "yes", "on")


from nodes.affine_node import AffineTransformNode
from nodes.noise_source_node import NoiseSourceNode
from nodes.hist_render_node import HistRenderNode
from nodes.identity_node import IdentityNode
from nodes.image_display_node import ImageDisplayNode
from nodes.image_merge_node import ImageMergeNode
from nodes.image_process_node import ImageProcessNode
from nodes.image_save_node import ImageSaveNode
from nodes.alpha_channel_brush_node import AlphaChannelBrushNode
from nodes.point_grid_deform_node import PointGridDeformNode
from nodes.math_transform_node import MathTransformNode
from nodes.node import Node
from nodes.random_router_node import RandomRouterNode
from nodes.timer_node import TimerSourceNode
from nodes.sample_on_trigger_node import SampleOnTriggerNode
from nodes.image_point_sampler_node import ImagePointSamplerNode
from numpy_qt import numpy_rgb_xy_to_qimage
from params_editor_qt import ParamsPanelQt


def _wheel_steps_pygame_like(angle_y: int) -> int:
    if angle_y == 0:
        return 0
    q = round(angle_y / 120.0)
    if q == 0:
        return 1 if angle_y > 0 else -1
    return int(q)


def _draw_affine_gizmo_xy(img: np.ndarray, node: Node, preview_panel: FractalPreviewPanel) -> None:
    from PIL import Image, ImageDraw

    tx = float(node.get_param("tx", 0.0))
    ty = float(node.get_param("ty", 0.0))
    a = float(node.get_param("a", 1.0))
    b = float(node.get_param("b", 0.0))
    c = float(node.get_param("c", 0.0))
    d = float(node.get_param("d", 1.0))
    o = preview_panel.world_to_local(tx, ty)
    xh = preview_panel.world_to_local(tx + a, ty + c)
    yh = preview_panel.world_to_local(tx + b, ty + d)
    ox, oy = o
    xx, xy = xh
    yx, yy = yh
    col_o = (250, 220, 70)
    col_x = (255, 110, 110)
    col_y = (110, 255, 140)
    col_poly = (180, 190, 210)
    p0 = (int(round(ox)), int(round(oy)))
    px = (int(round(xx)), int(round(xy)))
    py = (int(round(yx)), int(round(yy)))
    pxy = (int(round(xx + yx - ox)), int(round(xy + yy - oy)))
    pil = Image.fromarray(np.transpose(img, (1, 0, 2)))
    dr = ImageDraw.Draw(pil)
    dr.polygon([p0, px, pxy, py], outline=col_poly)
    dr.line([p0, px], fill=col_x, width=2)
    dr.line([p0, py], fill=col_y, width=2)
    for center, fill in ((p0, col_o), (px, col_x), (py, col_y)):
        x0, y0 = center
        dr.ellipse([x0 - 6, y0 - 6, x0 + 6, y0 + 6], fill=fill)
    img[:, :, :] = np.transpose(np.asarray(pil), (1, 0, 2))


def _draw_merge_affine_gizmos_xy(
    img: np.ndarray, node: ImageMergeNode, preview_panel: FractalPreviewPanel
) -> None:
    palettes = (
        ((120, 200, 255), (255, 130, 130), (130, 255, 160), (100, 140, 170)),
        ((255, 190, 110), (255, 90, 90), (100, 255, 130), (160, 120, 80)),
    )
    from PIL import Image, ImageDraw

    for layer in (0, 1):
        i = int(layer)
        tx = float(node.get_param(f"tx{i}", 0.0))
        ty = float(node.get_param(f"ty{i}", 0.0))
        a = float(node.get_param(f"a{i}", 1.0))
        b = float(node.get_param(f"b{i}", 0.0))
        c = float(node.get_param(f"c{i}", 0.0))
        d = float(node.get_param(f"d{i}", 1.0))
        o = preview_panel.world_to_local(tx, ty)
        xh = preview_panel.world_to_local(tx + a, ty + c)
        yh = preview_panel.world_to_local(tx + b, ty + d)
        ox, oy = o
        xx, xy = xh
        yx, yy = yh
        col_o, col_x, col_y, col_poly = palettes[layer]
        p0 = (int(round(ox)), int(round(oy)))
        px = (int(round(xx)), int(round(xy)))
        py = (int(round(yx)), int(round(yy)))
        pxy = (int(round(xx + yx - ox)), int(round(xy + yy - oy)))
        pil = Image.fromarray(np.transpose(img, (1, 0, 2)))
        dr = ImageDraw.Draw(pil)
        dr.polygon([p0, px, pxy, py], outline=col_poly)
        dr.line([p0, px], fill=col_x, width=2)
        dr.line([p0, py], fill=col_y, width=2)
        for center, fill in ((p0, col_o), (px, col_x), (py, col_y)):
            x0, y0 = center
            dr.ellipse([x0 - 6, y0 - 6, x0 + 6, y0 + 6], fill=fill)
        img[:, :, :] = np.transpose(np.asarray(pil), (1, 0, 2))


def _draw_hist_roi_gizmo_xy(img: np.ndarray, node: Node, preview_panel: FractalPreviewPanel) -> None:
    from PIL import Image, ImageDraw

    xr = node.get_param("x_range", (-1.0, 1.0))
    yr = node.get_param("y_range", (-1.0, 1.0))
    xmin, xmax = float(xr[0]), float(xr[1])
    ymin, ymax = float(yr[0]), float(yr[1])
    lx0, ly0 = preview_panel.world_to_local(xmin, ymax)
    lx1, ly1 = preview_panel.world_to_local(xmax, ymin)
    x0, x1 = min(lx0, lx1), max(lx0, lx1)
    y0, y1 = min(ly0, ly1), max(ly0, ly1)
    rx = int(round(x0))
    ry = int(round(y0))
    rw = int(round(max(1.0, x1 - x0)))
    rh = int(round(max(1.0, y1 - y0)))
    col = (120, 220, 255)
    col_fill = (60, 120, 150)
    col_corner = (255, 230, 120)
    pil = Image.fromarray(np.transpose(img, (1, 0, 2)))
    dr = ImageDraw.Draw(pil)
    dr.rectangle([rx, ry, rx + rw, ry + rh], outline=col, width=2)
    dr.rectangle([rx, ry, rx + rw, ry + rh], outline=col_fill, width=1)
    mx = rx + rw // 2
    my = ry + rh // 2
    for cx, cy in ((rx, my), (rx + rw, my), (mx, ry), (mx, ry + rh)):
        dr.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=col)
    for cx, cy in ((rx, ry), (rx + rw, ry), (rx, ry + rh), (rx + rw, ry + rh)):
        dr.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=col_corner)
    img[:, :, :] = np.transpose(np.asarray(pil), (1, 0, 2))


class EditorController:
    """Общее состояние: движок графа, превью, гизмо."""

    GIZMO_PICK_R = 11.0
    HIST_EDGE_PICK_R = 8.0
    HIST_MIN_SIZE = 1e-6
    AFF_GIZMO_EPS = 1e-12

    def __init__(self, main_window: QMainWindow) -> None:
        self.main_window = main_window
        font_cfg = EditorFontConfig(path=None, size=13)
        self.editor = NodeGraphEditor(viewport=(0, 0, 400, 400), font=font_cfg)
        self.preview_panel = FractalPreviewPanel(viewport=(0, 0, PREVIEW_PANEL_W, 400))
        self.affine_gizmo_drag: Optional[str] = None
        self.hist_roi_drag: Optional[str] = None
        self.hist_roi_state: Dict[str, float] = {}
        self.affine_gizmo_state: Dict[str, float] = {}
        self.point_warp_drag_sign: Optional[float] = None
        self.point_warp_node_id: Optional[str] = None
        self.point_warp_last_hit: Optional[Tuple[int, int]] = None
        self.point_warp_last_world: Optional[Tuple[float, float]] = None
        self.alpha_brush_drag_sign: Optional[float] = None
        self.alpha_brush_node_id: Optional[str] = None
        self.alpha_brush_last_hit: Optional[Tuple[int, int]] = None
        self.alpha_brush_last_world: Optional[Tuple[float, float]] = None
        # Undo batching for interactive preview edits (gizmo/brush/warp).
        self._hist_undo_batch_active: bool = False
        self._affine_undo_batch_active: bool = False
        self._point_warp_undo_batch_active: bool = False
        self._alpha_brush_undo_batch_active: bool = False
        self.splitter_drag: Optional[str] = None
        self._preview_ipc_layers: Optional[list] = None
        self.preview_pick_target: Optional[Tuple[str, str]] = None

    def mark_worker_graph_dirty(self) -> None:
        self.editor.mark_worker_graph_dirty()

    def preview_layers_for_render(self) -> list:
        ed = self.editor
        if ed.engine_subprocess is not None:
            blob = ed.engine_subprocess.drain_preview_to_latest()
            if blob is not None:
                self._preview_ipc_layers = decode_ipc_preview_layers(blob)
            if self._preview_ipc_layers is not None:
                return self._preview_ipc_layers
            return collect_preview_layers(ed.engine.nodes)
        self._preview_ipc_layers = None
        return collect_preview_layers(ed.engine.nodes)

    def add_node_at(self, kind: str, gx: float, gy: float) -> None:
        ed = self.editor
        off = 40.0 / ed.zoom
        if kind == "timer":
            ed.add_node(TimerSourceNode(frequency=2.0, active=False), gx - off, gy - 0.75 * off)
        elif kind == "sample_trigger":
            ed.add_node(SampleOnTriggerNode(), gx - off, gy - 0.75 * off)
        elif kind == "image_point_sampler":
            ed.add_node(ImagePointSamplerNode(), gx - off, gy - 0.75 * off)
        elif kind == "noise_source":
            ed.add_node(NoiseSourceNode(batch_size=256, k=5), gx - off, gy - 0.75 * off)
        elif kind == "affine":
            ed.add_node(AffineTransformNode(), gx - off, gy - 0.75 * off)
        elif kind == "identity":
            ed.add_node(IdentityNode(), gx - off, gy - 0.75 * off)
        elif kind == "router":
            ed.add_node(RandomRouterNode(n_outputs=3), gx - off, gy - 0.75 * off)
        elif kind == "hist":
            hnode = HistRenderNode()
            hnode.set_param("x_range", (-3.0, 3.0))
            hnode.set_param("y_range", (-3.0, 3.0))
            hnode.set_param("x_bins", 32)
            hnode.set_param("y_bins", 32)
            ed.add_node(hnode, gx - off, gy - 0.75 * off)
        elif kind == "display":
            ed.add_node(ImageDisplayNode(), gx - off, gy - 0.75 * off)
        elif kind == "imgproc":
            ed.add_node(ImageProcessNode(), gx - off, gy - 0.75 * off)
        elif kind == "imgsave":
            ed.add_node(ImageSaveNode(), gx - off, gy - 0.75 * off)
        elif kind == "merge":
            mnode = ImageMergeNode()
            mnode.set_param("x_range", (-3.0, 3.0))
            mnode.set_param("y_range", (-3.0, 3.0))
            mnode.set_param("x_bins", 32)
            mnode.set_param("y_bins", 32)
            ed.add_node(mnode, gx - off, gy - 0.75 * off)
        elif kind == "math":
            ed.add_node(MathTransformNode(), gx - off, gy - 0.75 * off)
        elif kind == "point_warp":
            ed.add_node(PointGridDeformNode(), gx - off, gy - 0.75 * off)
        elif kind == "alphabrush":
            anode = AlphaChannelBrushNode()
            anode.set_param("x_range", (-3.0, 3.0))
            anode.set_param("y_range", (-3.0, 3.0))
            anode.set_param("x_bins", 32)
            anode.set_param("y_bins", 32)
            anode.set_param("brush_radius_px", 10)
            anode.set_param("brush_strength", 0.25)
            anode.set_param("lmb_more_transparent", True)
            anode.set_param("falloff_mode", "linear")
            ed.add_node(anode, gx - off, gy - 0.75 * off)

    def run_action(self, action: str, pos: Tuple[int, int], target_id: Optional[str]) -> None:
        editor = self.editor
        preview_panel = self.preview_panel
        par = self.main_window
        if action == "save":
            mw = par
            if hasattr(mw, "schedule_graph_save_quick"):
                mw.schedule_graph_save_quick()
            return
        if action == "save_as":
            mw2 = par
            if hasattr(mw2, "schedule_graph_save_save_as"):
                mw2.schedule_graph_save_save_as()
            return
        if action == "load":
            editor._checkpoint_before_mutation()
            if isinstance(par, NodeEditorMainWindow):
                path = pick_load_graph_path(par)
                if path:
                    try:
                        with par._graph_io_progress_scope("load_progress_title") as progress_cb:
                            load_graph_from_path(editor, path, progress=progress_cb)
                    except Exception as e:
                        QMessageBox.warning(par, tr("load_error_title"), str(e))
                        return
                    editor.flush_worker_graph()
                    par._params.set_node(
                        editor._by_id(editor.selected_id) if editor.selected_id else None
                    )
                    par._preview.update()
                    par._graph.update()
            else:
                load_graph_interactive(editor, par)
            return
        if action == "import_graph":
            if isinstance(par, NodeEditorMainWindow):
                path = pick_import_graph_path(par)
                if not path:
                    return
                err: Optional[Exception] = None
                editor.history_begin_batch()
                try:
                    with par._graph_io_progress_scope("import_progress_title") as progress_cb:
                        import_graph_into_project(editor, path, progress=progress_cb)
                except Exception as e:
                    err = e
                finally:
                    editor.history_end_batch()
                if err is not None:
                    QMessageBox.warning(par, tr("load_error_title"), str(err))
                    return
                editor.flush_worker_graph()
                par._params.set_node(
                    editor._by_id(editor.selected_id) if editor.selected_id else None
                )
                par._preview.update()
                par._graph.update()
            else:
                path = pick_import_graph_path(par)
                if not path:
                    return
                err2: Optional[Exception] = None
                editor.history_begin_batch()
                try:
                    import_graph_into_project(editor, path)
                except Exception as e:
                    err2 = e
                finally:
                    editor.history_end_batch()
                if err2 is not None:
                    QMessageBox.warning(par, tr("load_error_title"), str(err2))
            return
        if action == "new_graph":
            editor._checkpoint_before_mutation()
            clear_graph(editor)
            preview_panel.reset_view()
            editor.zoom = 1.0
            editor.pan_x = editor.pan_y = 0.0
            return
        if action == "reset_preview":
            preview_panel.reset_view()
            return
        if action == "reset_graph":
            editor.zoom = 1.0
            editor.pan_x = editor.pan_y = 0.0
            return
        if action == "clear_port_data":
            if editor.engine_subprocess is not None:
                editor.engine_subprocess.clear_port_data()
            editor.clear_all_port_data()
            return
        if action.startswith("add_"):
            gx, gy = editor.screen_to_graph(float(editor.view_w // 2), float(editor.view_h // 2))
            self.add_node_at(action[4:], gx, gy)
            return
        if action.startswith("ctx_add_"):
            if editor.contains_screen(pos):
                lx, ly = editor.global_to_local(float(pos[0]), float(pos[1]))
                gx, gy = editor.screen_to_graph(lx, ly)
                self.add_node_at(action[8:], gx, gy)
            return
        node = editor._by_id(target_id) if target_id else None
        if action == "ctx_delete":
            for nid in list(editor.selected_ids):
                n = editor._by_id(nid)
                if n:
                    editor.remove_node(n)
                else:
                    editor.selected_ids.discard(nid)
            editor._sync_selected_id()
            if isinstance(par, NodeEditorMainWindow):
                par._params.set_node(
                    editor._by_id(editor.selected_id) if editor.selected_id else None
                )
        elif action == "ctx_disconnect":
            for nid in list(editor.selected_ids):
                n = editor._by_id(nid)
                if n:
                    editor.clear_connections(n)
        elif action == "toggle_engine":
            if editor.engine_subprocess is not None:
                editor.engine_subprocess.toggle_pause()
            else:
                editor.engine.toggle_pause()

    def setup_default_graph(self) -> None:
        ed = self.editor
        cx, cy = ed.view_w // 2 - 200, ed.view_h // 2
        timer = TimerSourceNode(frequency=4.0, active=False, name="timer")
        noise_src = NoiseSourceNode(
            batch_size=400, k=5, mu=0.0, sigma=0.35, name="noise"
        )
        affine = AffineTransformNode(name="affine")
        hist = HistRenderNode(name="hist")
        hist.set_param("x_range", (-3.0, 3.0))
        hist.set_param("y_range", (-3.0, 3.0))
        hist.set_param("x_bins", 48)
        hist.set_param("y_bins", 48)
        preview_sink = ImageDisplayNode(name="preview")
        imgproc = ImageProcessNode(name="imgproc")
        ed.add_node(timer, cx, cy)
        ed.add_node(noise_src, cx + 220, cy)
        ed.add_node(affine, cx + 330, cy)
        ed.add_node(hist, cx + 440, cy)
        ed.add_node(imgproc, cx + 440, cy + 80)
        ed.add_node(preview_sink, cx + 440, cy + 160)
        timer.connect(noise_src, "output", "trigger")
        noise_src.connect(affine, "output", "points")
        affine.connect(hist, "output", "points")
        timer.connect(hist, "output", "trigger")
        hist.connect(imgproc, "image", "image")
        imgproc.connect(preview_sink, "image", "image")

    # --- выделение / гизмо (как раньше) ---
    def _selected_affine_node(self) -> Optional[AffineTransformNode]:
        e = self.editor
        n = e._by_id(e.selected_id) if e.selected_id else None
        return n if isinstance(n, AffineTransformNode) else None

    def _selected_image_display_node(self) -> Optional[ImageDisplayNode]:
        e = self.editor
        n = e._by_id(e.selected_id) if e.selected_id else None
        return n if isinstance(n, ImageDisplayNode) else None

    def _selected_image_merge_node(self) -> Optional[ImageMergeNode]:
        e = self.editor
        n = e._by_id(e.selected_id) if e.selected_id else None
        return n if isinstance(n, ImageMergeNode) else None

    def _selected_grid_roi_node(self) -> Optional[Node]:
        e = self.editor
        n = e._by_id(e.selected_id) if e.selected_id else None
        return (
            n
            if isinstance(
                n,
                (
                    HistRenderNode,
                    ImagePointSamplerNode,
                    ImageMergeNode,
                    PointGridDeformNode,
                    AlphaChannelBrushNode,
                ),
            )
            else None
        )

    def _selected_point_warp_node(self) -> Optional[PointGridDeformNode]:
        e = self.editor
        n = e._by_id(e.selected_id) if e.selected_id else None
        return n if isinstance(n, PointGridDeformNode) else None

    def _selected_alpha_brush_node(self) -> Optional[AlphaChannelBrushNode]:
        e = self.editor
        n = e._by_id(e.selected_id) if e.selected_id else None
        return n if isinstance(n, AlphaChannelBrushNode) else None

    def _affine_handles_local(self, node: Node) -> Dict[str, Tuple[float, float]]:
        pp = self.preview_panel
        tx = float(node.get_param("tx", 0.0))
        ty = float(node.get_param("ty", 0.0))
        a = float(node.get_param("a", 1.0))
        b = float(node.get_param("b", 0.0))
        c = float(node.get_param("c", 0.0))
        d = float(node.get_param("d", 1.0))
        o = pp.world_to_local(tx, ty)
        xh = pp.world_to_local(tx + a, ty + c)
        yh = pp.world_to_local(tx + b, ty + d)
        return {"origin": o, "x": xh, "y": yh}

    def _pick_affine_handle(self, node: Node, lx: float, ly: float) -> Optional[str]:
        handles = self._affine_handles_local(node)
        best_name: Optional[str] = None
        best_d2 = self.GIZMO_PICK_R * self.GIZMO_PICK_R
        for name, (hx, hy) in handles.items():
            d2 = (hx - lx) ** 2 + (hy - ly) ** 2
            if d2 <= best_d2:
                best_name = name
                best_d2 = d2
        return best_name

    def _merge_affine_handles_local(
        self, node: ImageMergeNode, layer: int
    ) -> Dict[str, Tuple[float, float]]:
        pp = self.preview_panel
        i = int(layer)
        tx = float(node.get_param(f"tx{i}", 0.0))
        ty = float(node.get_param(f"ty{i}", 0.0))
        a = float(node.get_param(f"a{i}", 1.0))
        b = float(node.get_param(f"b{i}", 0.0))
        c = float(node.get_param(f"c{i}", 0.0))
        d = float(node.get_param(f"d{i}", 1.0))
        o = pp.world_to_local(tx, ty)
        xh = pp.world_to_local(tx + a, ty + c)
        yh = pp.world_to_local(tx + b, ty + d)
        return {"origin": o, "x": xh, "y": yh}

    def _pick_merge_affine_handle(self, node: ImageMergeNode, lx: float, ly: float) -> Optional[str]:
        best_name: Optional[str] = None
        best_d2 = self.GIZMO_PICK_R * self.GIZMO_PICK_R
        for layer in (0, 1):
            handles = self._merge_affine_handles_local(node, layer)
            prefix = f"{layer}:"
            for name, (hx, hy) in handles.items():
                d2 = (hx - lx) ** 2 + (hy - ly) ** 2
                if d2 <= best_d2:
                    best_name = prefix + name
                    best_d2 = d2
        return best_name

    def _hist_roi_local_rect(self, node: Node) -> Tuple[float, float, float, float]:
        pp = self.preview_panel
        xr = node.get_param("x_range", (-1.0, 1.0))
        yr = node.get_param("y_range", (-1.0, 1.0))
        xmin, xmax = float(xr[0]), float(xr[1])
        ymin, ymax = float(yr[0]), float(yr[1])
        lx0, ly0 = pp.world_to_local(xmin, ymax)
        lx1, ly1 = pp.world_to_local(xmax, ymin)
        x0, x1 = min(lx0, lx1), max(lx0, lx1)
        y0, y1 = min(ly0, ly1), max(ly0, ly1)
        return x0, y0, x1, y1

    def _pick_hist_roi_handle(self, node: Node, lx: float, ly: float) -> Optional[str]:
        x0, y0, x1, y1 = self._hist_roi_local_rect(node)
        r2 = self.HIST_EDGE_PICK_R * self.HIST_EDGE_PICK_R

        def _d2(ax: float, ay: float, bx: float, by: float) -> float:
            dx, dy = ax - bx, ay - by
            return dx * dx + dy * dy

        for name, cx, cy in (
            ("tl", x0, y0),
            ("tr", x1, y0),
            ("bl", x0, y1),
            ("br", x1, y1),
        ):
            if _d2(lx, ly, cx, cy) <= r2:
                return name
        inside = (x0 <= lx <= x1) and (y0 <= ly <= y1)
        near_l = abs(lx - x0) <= self.HIST_EDGE_PICK_R and (y0 - self.HIST_EDGE_PICK_R) <= ly <= (y1 + self.HIST_EDGE_PICK_R)
        near_r = abs(lx - x1) <= self.HIST_EDGE_PICK_R and (y0 - self.HIST_EDGE_PICK_R) <= ly <= (y1 + self.HIST_EDGE_PICK_R)
        near_t = abs(ly - y0) <= self.HIST_EDGE_PICK_R and (x0 - self.HIST_EDGE_PICK_R) <= lx <= (x1 + self.HIST_EDGE_PICK_R)
        near_b = abs(ly - y1) <= self.HIST_EDGE_PICK_R and (x0 - self.HIST_EDGE_PICK_R) <= lx <= (x1 + self.HIST_EDGE_PICK_R)
        if near_l:
            return "left"
        if near_r:
            return "right"
        if near_t:
            return "top"
        if near_b:
            return "bottom"
        if inside:
            # Для узла кисти: внутри прямоугольника не двигаем ROI,
            # чтобы ЛКМ/ПКМ были отданы под мазки.
            if isinstance(node, (PointGridDeformNode, AlphaChannelBrushNode)):
                return None
            return "move"
        return None

    def _affine_gizmo_begin(self, drag_spec: str, gnode: Node, wx: float, wy: float) -> None:
        if isinstance(gnode, ImageMergeNode):
            parts = drag_spec.split(":", 1)
            if len(parts) != 2:
                self.affine_gizmo_state = {}
                return
            _layer_s, kind = parts
            if kind == "origin":
                self.affine_gizmo_state = {}
                return
            li = int(_layer_s)
            txk, tyk = f"tx{li}", f"ty{li}"
            ak, bk, ck, dk = f"a{li}", f"b{li}", f"c{li}", f"d{li}"
        elif isinstance(gnode, (AffineTransformNode, ImageDisplayNode)):
            kind = drag_spec
            if kind == "origin":
                self.affine_gizmo_state = {}
                return
            txk, tyk, ak, bk, ck, dk = "tx", "ty", "a", "b", "c", "d"
        else:
            self.affine_gizmo_state = {}
            return
        self.affine_gizmo_state = {
            "wx0": float(wx),
            "wy0": float(wy),
            "tx0": float(gnode.get_param(txk, 0.0)),
            "ty0": float(gnode.get_param(tyk, 0.0)),
            "a0": float(gnode.get_param(ak, 1.0)),
            "b0": float(gnode.get_param(bk, 0.0)),
            "c0": float(gnode.get_param(ck, 0.0)),
            "d0": float(gnode.get_param(dk, 1.0)),
        }

    def _affine_gizmo_apply(
        self,
        gnode: Node,
        drag_spec: str,
        wx: float,
        wy: float,
        shift_rot: bool,
        ctrl_scale: bool,
    ) -> None:
        st = self.affine_gizmo_state
        if isinstance(gnode, ImageMergeNode):
            parts = drag_spec.split(":", 1)
            if len(parts) != 2:
                return
            _li_s, kind = parts
            li = int(_li_s)
            txk, tyk = f"tx{li}", f"ty{li}"
            ak, bk, ck, dk = f"a{li}", f"b{li}", f"c{li}", f"d{li}"
        elif isinstance(gnode, (AffineTransformNode, ImageDisplayNode)):
            kind = drag_spec
            txk, tyk, ak, bk, ck, dk = "tx", "ty", "a", "b", "c", "d"
        else:
            return
        tx = float(gnode.get_param(txk, 0.0))
        ty = float(gnode.get_param(tyk, 0.0))
        if kind == "origin":
            gnode.set_param(txk, wx)
            gnode.set_param(tyk, wy)
            return
        if kind not in ("x", "y"):
            return
        if shift_rot and st:
            tx0, ty0 = float(st["tx0"]), float(st["ty0"])
            a0, b0, c0, d0 = float(st["a0"]), float(st["b0"]), float(st["c0"]), float(st["d0"])
            m0x, m0y = float(st["wx0"]) - tx0, float(st["wy0"]) - ty0
            m1x, m1y = wx - tx0, wy - ty0
            r0, r1 = float(np.hypot(m0x, m0y)), float(np.hypot(m1x, m1y))
            if r0 < self.AFF_GIZMO_EPS or r1 < self.AFF_GIZMO_EPS:
                return
            dtheta = float(np.arctan2(m0x * m1y - m0y * m1x, m0x * m1x + m0y * m1y))
            ca, sa = float(np.cos(dtheta)), float(np.sin(dtheta))
            gnode.set_param(ak, ca * a0 - sa * c0)
            gnode.set_param(ck, sa * a0 + ca * c0)
            gnode.set_param(bk, ca * b0 - sa * d0)
            gnode.set_param(dk, sa * b0 + ca * d0)
            return
        if ctrl_scale and st:
            tx0, ty0 = float(st["tx0"]), float(st["ty0"])
            a0, b0, c0, d0 = float(st["a0"]), float(st["b0"]), float(st["c0"]), float(st["d0"])
            m0x, m0y = float(st["wx0"]) - tx0, float(st["wy0"]) - ty0
            m1x, m1y = wx - tx0, wy - ty0
            r0, r1 = float(np.hypot(m0x, m0y)), float(np.hypot(m1x, m1y))
            if r0 < self.AFF_GIZMO_EPS:
                return
            s = r1 / r0
            gnode.set_param(ak, s * a0)
            gnode.set_param(bk, s * b0)
            gnode.set_param(ck, s * c0)
            gnode.set_param(dk, s * d0)
            return
        if kind == "x":
            gnode.set_param(ak, wx - tx)
            gnode.set_param(ck, wy - ty)
        else:
            gnode.set_param(bk, wx - tx)
            gnode.set_param(dk, wy - ty)

    def _hist_roi_drag_update(self, wx: float, wy: float) -> None:
        drag = self.hist_roi_drag
        rnode = self._selected_grid_roi_node()
        if rnode is None or drag is None:
            return
        st = self.hist_roi_state
        if drag == "move":
            w, h = float(st.get("w", 1.0)), float(st.get("h", 1.0))
            dx, dy = float(st.get("dx", 0.0)), float(st.get("dy", 0.0))
            cx, cy = wx - dx, wy - dy
            rnode.set_param("x_range", (cx - 0.5 * w, cx + 0.5 * w))
            rnode.set_param("y_range", (cy - 0.5 * h, cy + 0.5 * h))
        elif drag == "left":
            xmax = float(st.get("xmax", wx + 1.0))
            rnode.set_param("x_range", (min(wx, xmax - self.HIST_MIN_SIZE), xmax))
        elif drag == "right":
            xmin = float(st.get("xmin", wx - 1.0))
            rnode.set_param("x_range", (xmin, max(wx, xmin + self.HIST_MIN_SIZE)))
        elif drag == "top":
            ymin = float(st.get("ymin", wy - 1.0))
            rnode.set_param("y_range", (ymin, max(wy, ymin + self.HIST_MIN_SIZE)))
        elif drag == "bottom":
            ymax = float(st.get("ymax", wy + 1.0))
            rnode.set_param("y_range", (min(wy, ymax - self.HIST_MIN_SIZE), ymax))
        elif drag == "tl":
            xmax0, ymin0 = float(st.get("xmax", wx + 1.0)), float(st.get("ymin", wy - 1.0))
            rnode.set_param("x_range", (min(wx, xmax0 - self.HIST_MIN_SIZE), xmax0))
            rnode.set_param("y_range", (ymin0, max(wy, ymin0 + self.HIST_MIN_SIZE)))
        elif drag == "tr":
            xmin0, ymin0 = float(st.get("xmin", wx - 1.0)), float(st.get("ymin", wy - 1.0))
            rnode.set_param("x_range", (xmin0, max(wx, xmin0 + self.HIST_MIN_SIZE)))
            rnode.set_param("y_range", (ymin0, max(wy, ymin0 + self.HIST_MIN_SIZE)))
        elif drag == "bl":
            xmax0, ymax0 = float(st.get("xmax", wx + 1.0)), float(st.get("ymax", wy + 1.0))
            rnode.set_param("x_range", (min(wx, xmax0 - self.HIST_MIN_SIZE), xmax0))
            rnode.set_param("y_range", (min(wy, ymax0 - self.HIST_MIN_SIZE), ymax0))
        elif drag == "br":
            xmin0, ymax0 = float(st.get("xmin", wx - 1.0)), float(st.get("ymax", wy + 1.0))
            rnode.set_param("x_range", (xmin0, max(wx, xmin0 + self.HIST_MIN_SIZE)))
            rnode.set_param("y_range", (min(wy, ymax0 - self.HIST_MIN_SIZE), ymax0))
        if isinstance(rnode, ImageMergeNode):
            rnode.emit_merged_if_possible()
        elif isinstance(rnode, PointGridDeformNode):
            rnode.emit_warp_if_possible()
        elif isinstance(rnode, AlphaChannelBrushNode):
            rnode.emit_brush_if_possible()


class PreviewPanelQt(QWidget):
    def __init__(self, ctrl: EditorController) -> None:
        super().__init__()
        self._ctrl = ctrl
        self.setMouseTracking(True)
        self._buf: Optional[np.ndarray] = None

    def resizeEvent(self, e: QResizeEvent) -> None:
        w, h = max(1, self.width()), max(1, self.height())
        self._ctrl.preview_panel.set_viewport((0, 0, w, h))
        self._buf = np.zeros((w, h, 3), dtype=np.uint8)
        super().resizeEvent(e)

    def paintEvent(self, _e: QPaintEvent) -> None:
        if self._buf is None:
            return
        pp = self._ctrl.preview_panel
        ed = self._ctrl.editor
        bg = getattr(ed, "preview_background_rgb", (0, 0, 0))
        layers = self._ctrl.preview_layers_for_render()
        pp.render_layers(self._buf, layers, background_rgb=bg)
        anode = self._ctrl._selected_affine_node()
        dnode = self._ctrl._selected_image_display_node()
        if anode is not None:
            _draw_affine_gizmo_xy(self._buf, anode, pp)
        elif dnode is not None:
            _draw_affine_gizmo_xy(self._buf, dnode, pp)
        rnode = self._ctrl._selected_grid_roi_node()
        if isinstance(rnode, ImageMergeNode):
            _draw_hist_roi_gizmo_xy(self._buf, rnode, pp)
            _draw_merge_affine_gizmos_xy(self._buf, rnode, pp)
        elif rnode is not None:
            _draw_hist_roi_gizmo_xy(self._buf, rnode, pp)

        # Рисуем mesh деформации точек для PointGridDeformNode.
        if isinstance(rnode, PointGridDeformNode):
            from PIL import Image, ImageDraw

            info = rnode.get_domain_info()
            if info is not None:
                x0, x1, y0, y1, xb, yb = info
                pil = Image.fromarray(np.transpose(self._buf, (1, 0, 2)))
                dr = ImageDraw.Draw(pil)
                # Точки узлов: base + delta
                # Для UI достаточно небольшой копии, иначе очень медленно.
                with rnode._lock:
                    delta = rnode._delta_disp.copy() if rnode._delta_disp is not None else None
                if delta is not None:
                    # Важно: x_bins/y_bins из params могут временно не совпадать
                    # с актуальным shape delta (после пересоздания/ресайза в ноде).
                    # Поэтому используем реальные размеры из delta.
                    yb = int(delta.shape[0])
                    xb = int(delta.shape[1])
                    step_i = 1 if xb <= 20 else max(1, xb // 20)
                    step_j = 1 if yb <= 20 else max(1, yb // 20)
                    # Полилинии сетки по y
                    for j in range(0, yb, step_j):
                        pts = []
                        fj = float(j) / float(max(yb - 1, 1))
                        y_ctrl = y0 + fj * (y1 - y0)
                        for i in range(0, xb, step_i):
                            fi = float(i) / float(max(xb - 1, 1))
                            x_ctrl = x0 + fi * (x1 - x0)
                            dx, dy = float(delta[j, i, 0]), float(delta[j, i, 1])
                            xw, yw = x_ctrl + dx, y_ctrl + dy
                            lx, ly = pp.world_to_local(xw, yw)
                            pts.append((int(round(lx)), int(round(ly))))
                        if len(pts) >= 2:
                            dr.line(pts, fill=(140, 200, 255), width=1)
                    # Полилинии сетки по x
                    for i in range(0, xb, step_i):
                        pts = []
                        fi = float(i) / float(max(xb - 1, 1))
                        x_ctrl = x0 + fi * (x1 - x0)
                        for j in range(0, yb, step_j):
                            fj = float(j) / float(max(yb - 1, 1))
                            y_ctrl = y0 + fj * (y1 - y0)
                            dx, dy = float(delta[j, i, 0]), float(delta[j, i, 1])
                            xw, yw = x_ctrl + dx, y_ctrl + dy
                            lx, ly = pp.world_to_local(xw, yw)
                            pts.append((int(round(lx)), int(round(ly))))
                        if len(pts) >= 2:
                            dr.line(pts, fill=(140, 200, 255), width=1)
                    pil_arr = np.asarray(pil)
                    self._buf[:, :, :] = np.transpose(pil_arr, (1, 0, 2))
        p = QPainter(self)
        p.drawImage(0, 0, numpy_rgb_xy_to_qimage(self._buf))

        # Для PointGridDeform показываем окружность радиуса кисти в позиции курсора (или последнего мазка).
        warp_node = self._ctrl._selected_point_warp_node()
        if warp_node is not None:
            cx_w: Optional[float] = None
            cy_w: Optional[float] = None
            mp = QCursor.pos()
            lp = self.mapFromGlobal(mp)
            pos = (int(lp.x()), int(lp.y()))
            if pp.contains_screen(pos):
                lx, ly = pp.global_to_local(float(pos[0]), float(pos[1]))
                wx, wy = pp.local_to_world(lx, ly)
                cx_w, cy_w = float(wx), float(wy)
            elif self._ctrl.point_warp_last_world is not None:
                cx_w, cy_w = self._ctrl.point_warp_last_world

            info = warp_node.get_domain_info()
            if cx_w is not None and cy_w is not None and info is not None:
                x0, x1, y0, y1, xb, yb = info
                if xb > 0 and yb > 0:
                    dx = (x1 - x0) / float(max(xb - 1, 1))
                    dy = (y1 - y0) / float(max(yb - 1, 1))
                    radius_cells = max(1.0, float(warp_node.get_param("brush_radius_px", 2)))
                    r_world = radius_cells * min(dx, dy)
                    clx, cly = pp.world_to_local(cx_w, cy_w)
                    rlx, _ = pp.world_to_local(cx_w + r_world, cy_w)
                    _, rly = pp.world_to_local(cx_w, cy_w + r_world)
                    r_px = max(1.0, 0.5 * (abs(rlx - clx) + abs(rly - cly)))
                    p.setPen(QPen(QColor(140, 200, 255), 1))
                    p.drawEllipse(
                        int(round(clx - r_px)),
                        int(round(cly - r_px)),
                        int(round(2.0 * r_px)),
                        int(round(2.0 * r_px)),
                    )

        # Для AlphaBrush показываем окружность радиуса кисти в позиции курсора (или последнего мазка).
        alpha_node = self._ctrl._selected_alpha_brush_node()
        if alpha_node is not None:
            cx_w: Optional[float] = None
            cy_w: Optional[float] = None
            mp = QCursor.pos()
            lp = self.mapFromGlobal(mp)
            pos = (int(lp.x()), int(lp.y()))
            if pp.contains_screen(pos):
                lx, ly = pp.global_to_local(float(pos[0]), float(pos[1]))
                wx, wy = pp.local_to_world(lx, ly)
                cx_w, cy_w = float(wx), float(wy)
            elif self._ctrl.alpha_brush_last_world is not None:
                cx_w, cy_w = self._ctrl.alpha_brush_last_world

            info = alpha_node._domain_and_bins()
            if cx_w is not None and cy_w is not None and info is not None:
                x0, x1, y0, y1, xb, yb = info
                if xb > 0 and yb > 0:
                    dx = (x1 - x0) / float(xb)
                    dy = (y1 - y0) / float(yb)
                    radius_cells = max(1.0, float(alpha_node.get_param("brush_radius_px", 2)))
                    # Радиус в world-единицах: как в редакторе узла, radius задан в индексах ячеек.
                    r_world = radius_cells * min(dx, dy)
                    clx, cly = pp.world_to_local(cx_w, cy_w)
                    rlx, _ = pp.world_to_local(cx_w + r_world, cy_w)
                    _, rly = pp.world_to_local(cx_w, cy_w + r_world)
                    r_px = max(1.0, 0.5 * (abs(rlx - clx) + abs(rly - cly)))
                    p.setPen(QPen(QColor(255, 220, 120), 1))
                    p.drawEllipse(
                        int(round(clx - r_px)),
                        int(round(cly - r_px)),
                        int(round(2.0 * r_px)),
                        int(round(2.0 * r_px)),
                    )
        p.end()
        self._update_cursor()

    def _update_cursor(self) -> None:
        mp = QCursor.pos()
        lp = self.mapFromGlobal(mp)
        pos = (int(lp.x()), int(lp.y()))
        c = self._ctrl
        pp = c.preview_panel
        cur = Qt.CursorShape.ArrowCursor
        if c.preview_pick_target is not None:
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
            return
        if not pp.contains_screen(pos):
            self.setCursor(QCursor(cur))
            return
        anode = c._selected_affine_node()
        if anode is not None:
            lx, ly = pp.global_to_local(float(pos[0]), float(pos[1]))
            if c._pick_affine_handle(anode, lx, ly) is not None:
                cur = Qt.CursorShape.PointingHandCursor
        if cur == Qt.CursorShape.ArrowCursor:
            dnode = c._selected_image_display_node()
            if dnode is not None:
                lx, ly = pp.global_to_local(float(pos[0]), float(pos[1]))
                if c._pick_affine_handle(dnode, lx, ly) is not None:
                    cur = Qt.CursorShape.PointingHandCursor
        if cur == Qt.CursorShape.ArrowCursor:
            m = c._selected_image_merge_node()
            if m is not None:
                lx, ly = pp.global_to_local(float(pos[0]), float(pos[1]))
                if c._pick_merge_affine_handle(m, lx, ly) is not None:
                    cur = Qt.CursorShape.PointingHandCursor
        if cur == Qt.CursorShape.ArrowCursor:
            rn = c._selected_grid_roi_node()
            if rn is not None:
                lx, ly = pp.global_to_local(float(pos[0]), float(pos[1]))
                h = c._pick_hist_roi_handle(rn, lx, ly)
                if h in ("left", "right"):
                    cur = Qt.CursorShape.SizeHorCursor
                elif h in ("top", "bottom"):
                    cur = Qt.CursorShape.SizeVerCursor
                elif h in ("tl", "br"):
                    cur = Qt.CursorShape.SizeFDiagCursor
                elif h in ("tr", "bl"):
                    cur = Qt.CursorShape.SizeBDiagCursor
                elif h == "move":
                    cur = Qt.CursorShape.SizeAllCursor
        hd = c.hist_roi_drag
        if hd is not None:
            if hd in ("left", "right"):
                cur = Qt.CursorShape.SizeHorCursor
            elif hd in ("top", "bottom"):
                cur = Qt.CursorShape.SizeVerCursor
            elif hd in ("tl", "br"):
                cur = Qt.CursorShape.SizeFDiagCursor
            elif hd in ("tr", "bl"):
                cur = Qt.CursorShape.SizeBDiagCursor
            elif hd == "move":
                cur = Qt.CursorShape.SizeAllCursor
        if c.affine_gizmo_drag is not None:
            cur = Qt.CursorShape.PointingHandCursor
        if cur == Qt.CursorShape.ArrowCursor and c._selected_point_warp_node() is not None:
            cur = Qt.CursorShape.CrossCursor
        self.setCursor(QCursor(cur))

    def wheelEvent(self, event: QWheelEvent) -> None:
        steps = _wheel_steps_pygame_like(event.angleDelta().y())
        pos = (int(event.position().x()), int(event.position().y()))
        pp = self._ctrl.preview_panel
        if pp.contains_screen(pos):
            mlx, mly = pp.global_to_local(float(pos[0]), float(pos[1]))
            fac = PREVIEW_ZOOM_STEP if steps > 0 else 1.0 / PREVIEW_ZOOM_STEP
            pp.zoom_at(mlx, mly, fac)
        event.accept()
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = (int(event.position().x()), int(event.position().y()))
        c = self._ctrl
        pp = c.preview_panel
        if event.button() == Qt.MouseButton.MiddleButton and pp.contains_screen(pos):
            pp._panning = True
            pp._pan_last = pp.global_to_local(float(pos[0]), float(pos[1]))
            event.accept()
            return
        if not pp.contains_screen(pos):
            return
        if c.preview_pick_target is not None and event.button() == Qt.MouseButton.RightButton:
            mw = c.main_window
            if hasattr(mw, "_cancel_preview_pick"):
                mw._cancel_preview_pick()
            event.accept()
            self.update()
            return
        if c.preview_pick_target is not None and event.button() == Qt.MouseButton.LeftButton:
            if self._buf is not None:
                x = int(np.clip(pos[0], 0, self._buf.shape[0] - 1))
                y = int(np.clip(pos[1], 0, self._buf.shape[1] - 1))
                rgb = (
                    int(self._buf[x, y, 0]),
                    int(self._buf[x, y, 1]),
                    int(self._buf[x, y, 2]),
                )
                mw = c.main_window
                if hasattr(mw, "_on_preview_color_picked"):
                    mw._on_preview_color_picked(rgb)
            event.accept()
            self.update()
            return

        # Кистевое редактирование PointGridDeform (ЛКМ / ПКМ).
        warp_node = c._selected_point_warp_node()
        if warp_node is not None and event.button() in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.RightButton,
        ):
            # Если клик по ручке ROI (resize), то отдать управление ресайзу.
            lx, ly = pp.global_to_local(float(pos[0]), float(pos[1]))
            handle = c._pick_hist_roi_handle(warp_node, lx, ly)
            if handle is None:
                # Игнорируем affine-цепочку display/merge: применяем координаты курсора напрямую в домен узла.
                wx, wy = pp.local_to_world(lx, ly)
                px, py = float(wx), float(wy)
                sign = -1.0 if event.button() == Qt.MouseButton.LeftButton else 1.0
                last_w = c.point_warp_last_world
                mvx = 0.0 if last_w is None else float(px - last_w[0])
                mvy = 0.0 if last_w is None else float(py - last_w[1])
                hit = warp_node.paint_at_domain(px, py, sign, mvx=mvx, mvy=mvy)
                if hit is not None and hit != c.point_warp_last_hit:
                    if not c._point_warp_undo_batch_active:
                        c.editor._checkpoint_before_mutation(
                            UndoScope(full=False, node_ids={warp_node.id})
                        )
                        c.editor.history_begin_batch()
                        c._point_warp_undo_batch_active = True
                    c.point_warp_drag_sign = sign
                    c.point_warp_node_id = warp_node.id
                    c.point_warp_last_hit = hit
                    c.point_warp_last_world = (float(px), float(py))
                    c.mark_worker_graph_dirty()
                    event.accept()
                    self.update()
                    return

        # Кистевое редактирование AlphaChannelBrush (ЛКМ / ПКМ).
        alpha_node = c._selected_alpha_brush_node()
        if (
            alpha_node is not None
            and event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton)
        ):
            lx, ly = pp.global_to_local(float(pos[0]), float(pos[1]))
            handle = c._pick_hist_roi_handle(alpha_node, lx, ly)
            if handle is None:
                wx, wy = pp.local_to_world(lx, ly)
                px, py = float(wx), float(wy)
                base_sign = -1.0 if event.button() == Qt.MouseButton.LeftButton else 1.0
                if not bool(alpha_node.get_param("lmb_more_transparent", True)):
                    base_sign = -base_sign
                hit = alpha_node.paint_at_domain(px, py, base_sign)
                if hit is not None and hit != c.alpha_brush_last_hit:
                    if not c._alpha_brush_undo_batch_active:
                        c.editor._checkpoint_before_mutation(
                            UndoScope(full=False, node_ids={alpha_node.id})
                        )
                        c.editor.history_begin_batch()
                        c._alpha_brush_undo_batch_active = True
                    c.alpha_brush_drag_sign = base_sign
                    c.alpha_brush_node_id = alpha_node.id
                    c.alpha_brush_last_hit = hit
                    c.alpha_brush_last_world = (float(px), float(py))
                    c.mark_worker_graph_dirty()
                    event.accept()
                    self.update()
                    return

        # Остальное — только ЛКМ (гизмo-редактирование).
        if event.button() != Qt.MouseButton.LeftButton:
            return
        anode = c._selected_affine_node()
        if anode is not None:
            lx, ly = pp.global_to_local(float(pos[0]), float(pos[1]))
            h = c._pick_affine_handle(anode, lx, ly)
            if h is not None:
                if not c._affine_undo_batch_active:
                    c.editor._checkpoint_before_mutation(
                        UndoScope(full=False, node_ids={anode.id})
                    )
                    c.editor.history_begin_batch()
                    c._affine_undo_batch_active = True
                c.affine_gizmo_drag = h
                wx, wy = pp.local_to_world(lx, ly)
                c._affine_gizmo_begin(h, anode, wx, wy)
                event.accept()
                return
        dnode = c._selected_image_display_node()
        if dnode is not None:
            lx, ly = pp.global_to_local(float(pos[0]), float(pos[1]))
            h = c._pick_affine_handle(dnode, lx, ly)
            if h is not None:
                if not c._affine_undo_batch_active:
                    c.editor._checkpoint_before_mutation(
                        UndoScope(full=False, node_ids={dnode.id})
                    )
                    c.editor.history_begin_batch()
                    c._affine_undo_batch_active = True
                c.affine_gizmo_drag = h
                wx, wy = pp.local_to_world(lx, ly)
                c._affine_gizmo_begin(h, dnode, wx, wy)
                event.accept()
                return
        mnode = c._selected_image_merge_node()
        if mnode is not None:
            lx, ly = pp.global_to_local(float(pos[0]), float(pos[1]))
            mh = c._pick_merge_affine_handle(mnode, lx, ly)
            if mh is not None:
                if not c._affine_undo_batch_active:
                    c.editor._checkpoint_before_mutation(
                        UndoScope(full=False, node_ids={mnode.id})
                    )
                    c.editor.history_begin_batch()
                    c._affine_undo_batch_active = True
                c.affine_gizmo_drag = mh
                wx, wy = pp.local_to_world(lx, ly)
                c._affine_gizmo_begin(mh, mnode, wx, wy)
                event.accept()
                return
        rnode = c._selected_grid_roi_node()
        if rnode is not None:
            lx, ly = pp.global_to_local(float(pos[0]), float(pos[1]))
            handle = c._pick_hist_roi_handle(rnode, lx, ly)
            if handle is not None:
                if not c._hist_undo_batch_active:
                    c.editor._checkpoint_before_mutation(
                        UndoScope(full=False, node_ids={rnode.id})
                    )
                    c.editor.history_begin_batch()
                    c._hist_undo_batch_active = True
                c.hist_roi_drag = handle
                xr = rnode.get_param("x_range", (-1.0, 1.0))
                yr = rnode.get_param("y_range", (-1.0, 1.0))
                xmin, xmax = float(xr[0]), float(xr[1])
                ymin, ymax = float(yr[0]), float(yr[1])
                wx, wy = pp.local_to_world(lx, ly)
                c.hist_roi_state = {}
                if handle == "move":
                    c.hist_roi_state["dx"] = wx - 0.5 * (xmin + xmax)
                    c.hist_roi_state["dy"] = wy - 0.5 * (ymin + ymax)
                    c.hist_roi_state["w"] = max(c.HIST_MIN_SIZE, xmax - xmin)
                    c.hist_roi_state["h"] = max(c.HIST_MIN_SIZE, ymax - ymin)
                elif handle == "left":
                    c.hist_roi_state["xmax"] = xmax
                elif handle == "right":
                    c.hist_roi_state["xmin"] = xmin
                elif handle == "top":
                    c.hist_roi_state["ymin"] = ymin
                elif handle == "bottom":
                    c.hist_roi_state["ymax"] = ymax
                elif handle == "tl":
                    c.hist_roi_state["xmax"] = xmax
                    c.hist_roi_state["ymin"] = ymin
                elif handle == "tr":
                    c.hist_roi_state["xmin"] = xmin
                    c.hist_roi_state["ymin"] = ymin
                elif handle == "bl":
                    c.hist_roi_state["xmax"] = xmax
                    c.hist_roi_state["ymax"] = ymax
                elif handle == "br":
                    c.hist_roi_state["xmin"] = xmin
                    c.hist_roi_state["ymax"] = ymax
                event.accept()
                return

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = (int(event.position().x()), int(event.position().y()))
        c = self._ctrl
        pp = c.preview_panel
        # Мазки PointGridDeform по ходу движения.
        if (
            c.point_warp_drag_sign is not None
            and c.point_warp_node_id is not None
            and pp.contains_screen(pos)
        ):
            anode = c.editor._by_id(c.point_warp_node_id)
            if isinstance(anode, PointGridDeformNode):
                lx, ly = pp.global_to_local(float(pos[0]), float(pos[1]))
                wx, wy = pp.local_to_world(lx, ly)
                px, py = float(wx), float(wy)

                hit = anode.hit_test_domain(px, py)
                last_w = c.point_warp_last_world
                mvx = 0.0 if last_w is None else float(px - last_w[0])
                mvy = 0.0 if last_w is None else float(py - last_w[1])
                mv_len = float(np.hypot(mvx, mvy))
                if hit is not None and (hit != c.point_warp_last_hit or mv_len > 1e-6):
                    anode.paint_at_domain(
                        px,
                        py,
                        float(c.point_warp_drag_sign),
                        mvx=mvx,
                        mvy=mvy,
                    )
                    c.point_warp_last_hit = hit
                    c.point_warp_last_world = (float(px), float(py))
                    c.mark_worker_graph_dirty()
                    self.update()
                    return

        # Мазки AlphaChannelBrush по ходу движения (ЛКМ / ПКМ).
        if (
            c.alpha_brush_drag_sign is not None
            and c.alpha_brush_node_id is not None
            and pp.contains_screen(pos)
        ):
            anode = c.editor._by_id(c.alpha_brush_node_id)
            if isinstance(anode, AlphaChannelBrushNode):
                lx, ly = pp.global_to_local(float(pos[0]), float(pos[1]))
                wx, wy = pp.local_to_world(lx, ly)
                px, py = float(wx), float(wy)

                hit = anode.hit_test_domain(px, py)
                last_w = c.alpha_brush_last_world
                mvx = 0.0 if last_w is None else float(px - last_w[0])
                mvy = 0.0 if last_w is None else float(py - last_w[1])
                mv_len = float(np.hypot(mvx, mvy))
                if hit is not None and (hit != c.alpha_brush_last_hit or mv_len > 1e-6):
                    anode.paint_at_domain(px, py, float(c.alpha_brush_drag_sign))
                    c.alpha_brush_last_hit = hit
                    c.alpha_brush_last_world = (float(px), float(py))
                    c.mark_worker_graph_dirty()
                    self.update()
                    return

        if c.affine_gizmo_drag is not None:
            mods = event.modifiers()
            shift_rot = bool(mods & Qt.KeyboardModifier.ShiftModifier)
            ctrl_scale = bool(
                mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)
            ) and not shift_rot
            gnode = c.editor._by_id(c.editor.selected_id) if c.editor.selected_id else None
            lx, ly = pp.global_to_local(float(pos[0]), float(pos[1]))
            wx, wy = pp.local_to_world(lx, ly)
            if isinstance(gnode, (AffineTransformNode, ImageDisplayNode)):
                c._affine_gizmo_apply(gnode, c.affine_gizmo_drag, wx, wy, shift_rot, ctrl_scale)
            elif isinstance(gnode, ImageMergeNode):
                c._affine_gizmo_apply(gnode, c.affine_gizmo_drag, wx, wy, shift_rot, ctrl_scale)
                gnode.emit_merged_if_possible()
            c.mark_worker_graph_dirty()
            self.update()
            return
        if c.hist_roi_drag is not None:
            lx, ly = pp.global_to_local(float(pos[0]), float(pos[1]))
            wx, wy = pp.local_to_world(lx, ly)
            c._hist_roi_drag_update(wx, wy)
            c.mark_worker_graph_dirty()
            self.update()
            return
        if pp._panning and pp._pan_last is not None:
            lx, ly = pp.global_to_local(float(pos[0]), float(pos[1]))
            lx0, ly0 = pp._pan_last
            pp.pan_pixels(lx - lx0, ly - ly0)
            pp._pan_last = (lx, ly)
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        c = self._ctrl
        pp = c.preview_panel
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            if c._point_warp_undo_batch_active:
                c.editor.history_end_batch()
                c._point_warp_undo_batch_active = False
            if c._alpha_brush_undo_batch_active:
                c.editor.history_end_batch()
                c._alpha_brush_undo_batch_active = False
            c.point_warp_drag_sign = None
            c.point_warp_node_id = None
            c.point_warp_last_hit = None
            c.point_warp_last_world = None
            c.alpha_brush_drag_sign = None
            c.alpha_brush_node_id = None
            c.alpha_brush_last_hit = None
            c.alpha_brush_last_world = None
        if event.button() == Qt.MouseButton.LeftButton:
            if c._affine_undo_batch_active:
                c.editor.history_end_batch()
                c._affine_undo_batch_active = False
            if c._hist_undo_batch_active:
                c.editor.history_end_batch()
                c._hist_undo_batch_active = False
            c.affine_gizmo_drag = None
            c.affine_gizmo_state = {}
            c.hist_roi_drag = None
            c.hist_roi_state = {}
        if event.button() == Qt.MouseButton.MiddleButton:
            pp._panning = False
            pp._pan_last = None
        self.update()


class GraphPanelQt(QWidget):
    def __init__(self, ctrl: EditorController, params_panel: ParamsPanelQt) -> None:
        super().__init__()
        self._ctrl = ctrl
        self._params = params_panel
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        # Полная отрисовка виджета каждый кадр — без лишнего compositing родителя.
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

    def _selected_affine_nodes(self, ed: NodeGraphEditor) -> List[AffineTransformNode]:
        out: List[AffineTransformNode] = []
        for nid in ed.selected_ids:
            n = ed._by_id(nid)
            if isinstance(n, AffineTransformNode):
                out.append(n)
        return out

    def _selected_math_transform_nodes(self, ed: NodeGraphEditor) -> List[MathTransformNode]:
        out: List[MathTransformNode] = []
        for nid in ed.selected_ids:
            n = ed._by_id(nid)
            if isinstance(n, MathTransformNode):
                out.append(n)
        return out

    def _apply_random_affine_and_math_params(
        self,
        affines: List[AffineTransformNode],
        maths: List[MathTransformNode],
    ) -> None:
        if not affines and not maths:
            return
        ed = self._ctrl.editor
        ids = {n.id for n in affines} | {n.id for n in maths}
        ed._checkpoint_before_mutation(UndoScope(full=False, node_ids=ids))
        ed.history_begin_batch()
        try:
            for n in affines:
                for k in ("a", "b", "c", "d", "tx", "ty"):
                    n.set_param(k, random.uniform(-1.0, 1.0))
            mode_choices = MathTransformNode._MODE_CHOICES
            for n in maths:
                n.set_param("mode", random.choice(mode_choices)[0])
        finally:
            ed.history_end_batch()
        ed.mark_worker_graph_dirty()
        self._sync_params()
        self.update()

    def resizeEvent(self, e: QResizeEvent) -> None:
        w, h = max(1, self.width()), max(1, self.height())
        self._ctrl.editor.set_viewport((0, 0, w, h))
        super().resizeEvent(e)

    def leaveEvent(self, event: Any) -> None:
        super().leaveEvent(event)
        self.unsetCursor()

    def paintEvent(self, _e: QPaintEvent) -> None:
        p = QPainter(self)
        self._ctrl.editor.render_qt(p)
        p.end()

    def wheelEvent(self, event: QWheelEvent) -> None:
        steps = _wheel_steps_pygame_like(event.angleDelta().y())
        pos = (int(event.position().x()), int(event.position().y()))
        ed = self._ctrl.editor
        if ed.contains_screen(pos):
            mlx, mly = ed.global_to_local(float(pos[0]), float(pos[1]))
            fac = ed.ZOOM_STEP if steps > 0 else 1.0 / ed.ZOOM_STEP
            ed.zoom_at_screen_point(mlx, mly, fac)
        event.accept()
        self.update()

    def contextMenuEvent(self, e: QContextMenuEvent) -> None:
        ed = self._ctrl.editor
        pos = (int(e.pos().x()), int(e.pos().y()))
        menu = QMenu(self)
        lx, ly = ed.global_to_local(float(pos[0]), float(pos[1]))
        body = ed.hit_test_body(lx, ly)
        conn = ed.hit_test_connection(lx, ly)
        note_hit = ed.hit_test_note(lx, ly) if body is None else None
        ghit = (
            ed.hit_test_group(lx, ly)
            if body is None and conn is None and note_hit is None
            else None
        )
        gx, gy = ed.screen_to_graph(lx, ly)

        def add_act(title: str, act_id: str, tid: Optional[str]) -> None:
            a = QAction(title, self)
            a.triggered.connect(lambda: self._ctrl.run_action(act_id, pos, tid))
            menu.addAction(a)

        def add_cb(title: str, cb: Any, enabled: bool = True) -> None:
            a = QAction(title, self)
            a.setEnabled(enabled)
            a.triggered.connect(cb)
            menu.addAction(a)

        if conn is not None and body is None and note_hit is None and ghit is None:
            if conn not in ed.selected_connections:
                ed.selected_connections = {conn}
            n_sel_conn = len(ed.selected_connections)
            del_label = (
                tr("ctx_delete_connections")
                if n_sel_conn == 1
                else tr("ctx_delete_connections_n", n=n_sel_conn)
            )
            add_cb(
                del_label,
                lambda: (ed.delete_selected_connections(), self._sync_params(), self.update()),
                enabled=bool(ed.selected_connections),
            )
            menu.addSeparator()
            clip_nodes = bool(ed.selected_ids)
            clip_notes = bool(ed.selected_note_ids)
            clip_grp = bool(ed.selected_group_ids)
            add_cb(
                tr("ctx_copy"),
                lambda: ed.copy_selected_to_clipboard(),
                enabled=clip_nodes or clip_notes or clip_grp,
            )
            add_cb(
                tr("ctx_cut"),
                lambda: (ed.cut_selected_to_clipboard(), self._sync_params(), self.update()),
                enabled=clip_nodes or clip_notes or clip_grp,
            )
            add_cb(
                tr("ctx_paste"),
                lambda: (ed.paste_from_clipboard(gx, gy), self._sync_params(), self.update()),
            )
            menu.addSeparator()
            add_act(tr("ctx_add_affine_here"), "ctx_add_affine", None)
            add_act(tr("ctx_add_hist_here"), "ctx_add_hist", None)
            add_act(tr("ctx_add_merge_here"), "ctx_add_merge", None)
            add_act(tr("ctx_add_imgproc_here"), "ctx_add_imgproc", None)
            add_act(tr("ctx_add_imgsave_here"), "ctx_add_imgsave", None)
            add_act(tr("ctx_add_display_here"), "ctx_add_display", None)
            add_act(tr("ctx_add_alphabrush_here"), "ctx_add_alphabrush", None)
            add_act(tr("ctx_add_point_warp_here"), "ctx_add_point_warp", None)
        elif ghit is not None:
            ed.selected_group_ids = {ghit}
            ed.selected_ids.clear()
            ed.selected_note_ids.clear()
            ed.selected_connections.clear()
            ed._sync_selected_id()
            self._sync_params()

            def _do_rename() -> None:
                g = ed._group_by_id(ghit)
                if not g:
                    return
                cur = str(g.get("title", ""))
                text, ok = QInputDialog.getText(
                    self, tr("ctx_graph_rename"), tr("ctx_graph_rename_prompt"), text=cur
                )
                if ok and text.strip():
                    ed.rename_graph_group(ghit, text.strip())
                    self.update()

            add_cb(
                tr("ctx_graph_rename"),
                _do_rename,
            )
            add_cb(
                tr("ctx_graph_toggle_collapsed"),
                lambda: (ed.toggle_graph_group_collapsed(ghit), self.update()),
            )
            add_cb(
                tr("ctx_graph_ungroup"),
                lambda: (
                    ed.remove_graph_group(ghit),
                    self._sync_params(),
                    self.update(),
                ),
            )
            menu.addSeparator()
            add_cb(tr("ctx_copy"), lambda: ed.copy_selected_to_clipboard())
            add_cb(
                tr("ctx_cut"),
                lambda: (ed.cut_selected_to_clipboard(), self._sync_params(), self.update()),
            )
            add_cb(
                tr("ctx_paste"),
                lambda: (ed.paste_from_clipboard(gx, gy), self._sync_params(), self.update()),
            )
            menu.addSeparator()
            add_act(tr("ctx_add_affine_here"), "ctx_add_affine", None)
            add_act(tr("ctx_add_hist_here"), "ctx_add_hist", None)
        elif note_hit is not None:
            if note_hit not in ed.selected_note_ids:
                ed.selected_note_ids = {note_hit}
            ed.selected_ids.clear()
            ed.selected_connections.clear()
            ed.selected_group_ids.clear()
            ed._sync_selected_id()
            add_cb(
                tr("ctx_edit_graph_note"),
                lambda: (self._edit_graph_note_by_id(note_hit), self.update()),
            )
            add_cb(
                tr("ctx_delete_graph_note"),
                lambda: (ed.remove_graph_notes({note_hit}), self.update()),
            )
            menu.addSeparator()
            has_note_sel = bool(ed.selected_note_ids)
            add_cb(tr("ctx_copy"), lambda: ed.copy_selected_to_clipboard(), enabled=has_note_sel)
            add_cb(
                tr("ctx_cut"),
                lambda: (ed.cut_selected_to_clipboard(), self._sync_params(), self.update()),
                enabled=has_note_sel,
            )
            add_cb(
                tr("ctx_paste"),
                lambda: (ed.paste_from_clipboard(gx, gy), self._sync_params(), self.update()),
            )
            menu.addSeparator()
            add_cb(
                tr("ctx_add_graph_note_here"),
                lambda: (self._create_graph_note_at(gx, gy), self.update()),
            )
        elif body is not None:
            if body.id not in ed.selected_ids:
                ed.selected_ids = {body.id}
                ed._sync_selected_id()
            ed.selected_connections.clear()
            ed.selected_note_ids.clear()
            ed.selected_group_ids.clear()
            self._sync_params()
            has_sel = bool(ed.selected_ids)
            add_cb(tr("ctx_copy"), lambda: ed.copy_selected_to_clipboard(), enabled=has_sel)
            add_cb(
                tr("ctx_cut"),
                lambda: (ed.cut_selected_to_clipboard(), self._sync_params(), self.update()),
                enabled=has_sel,
            )
            add_cb(
                tr("ctx_paste"),
                lambda: (ed.paste_from_clipboard(gx, gy), self._sync_params(), self.update()),
            )
            menu.addSeparator()
            n_sel = len(ed.selected_ids)
            disc = (
                tr("ctx_disconnect_all_n", n=n_sel)
                if n_sel > 1
                else tr("ctx_disconnect_all")
            )
            dele = tr("ctx_delete_many") if n_sel > 1 else tr("ctx_delete_node")
            add_act(disc, "ctx_disconnect", body.id)
            add_act(dele, "ctx_delete", body.id)
            sel_aff = self._selected_affine_nodes(ed)
            sel_math = self._selected_math_transform_nodes(ed)
            if sel_aff or sel_math:
                menu.addSeparator()
                add_cb(
                    tr("ctx_affine_random_params"),
                    lambda: self._apply_random_affine_and_math_params(sel_aff, sel_math),
                )
            menu.addSeparator()
            add_act(tr("ctx_add_affine_here"), "ctx_add_affine", None)
            add_act(tr("ctx_add_hist_here"), "ctx_add_hist", None)
            add_act(tr("ctx_add_merge_here"), "ctx_add_merge", None)
            add_act(tr("ctx_add_imgproc_here"), "ctx_add_imgproc", None)
            add_act(tr("ctx_add_imgsave_here"), "ctx_add_imgsave", None)
            add_act(tr("ctx_add_display_here"), "ctx_add_display", None)
            add_act(tr("ctx_add_alphabrush_here"), "ctx_add_alphabrush", None)
            add_act(tr("ctx_add_point_warp_here"), "ctx_add_point_warp", None)
        else:
            if conn is None:
                ed.selected_connections.clear()
            has_sel = bool(ed.selected_ids)
            has_note_sel = bool(ed.selected_note_ids)
            has_grp_sel = bool(ed.selected_group_ids)
            add_cb(
                tr("ctx_add_graph_note_here"),
                lambda: (self._create_graph_note_at(gx, gy), self.update()),
            )
            menu.addSeparator()
            add_cb(
                tr("ctx_copy"),
                lambda: ed.copy_selected_to_clipboard(),
                enabled=has_sel or has_note_sel or has_grp_sel,
            )
            add_cb(
                tr("ctx_cut"),
                lambda: (ed.cut_selected_to_clipboard(), self._sync_params(), self.update()),
                enabled=has_sel or has_note_sel or has_grp_sel,
            )
            add_cb(
                tr("ctx_paste"),
                lambda: (ed.paste_from_clipboard(gx, gy), self._sync_params(), self.update()),
            )
            add_cb(
                tr("ctx_graph_group_nodes"),
                lambda: (
                    ed.create_graph_group_from_selection(),
                    self._sync_params(),
                    self.update(),
                ),
                enabled=has_sel or has_note_sel,
            )
            add_cb(
                tr("ctx_delete_many"),
                lambda: (
                    self._ctrl.main_window._delete_selected(),
                    self._sync_params(),
                    self.update(),
                ),
                enabled=has_sel or has_note_sel or has_grp_sel,
            )
            sel_aff_bg = self._selected_affine_nodes(ed)
            sel_math_bg = self._selected_math_transform_nodes(ed)
            if sel_aff_bg or sel_math_bg:
                menu.addSeparator()
                add_cb(
                    tr("ctx_affine_random_params"),
                    lambda: self._apply_random_affine_and_math_params(
                        sel_aff_bg, sel_math_bg
                    ),
                )
            menu.addSeparator()
            add_act(tr("ctx_add_timer"), "ctx_add_timer", None)
            add_act(tr("ctx_add_sample_trigger"), "ctx_add_sample_trigger", None)
            add_act(tr("ctx_add_image_point_sampler"), "ctx_add_image_point_sampler", None)
            add_act(tr("ctx_add_noise_source"), "ctx_add_noise_source", None)
            add_act(tr("ctx_add_affine"), "ctx_add_affine", None)
            add_act(tr("ctx_add_identity"), "ctx_add_identity", None)
            add_act(tr("ctx_add_router"), "ctx_add_router", None)
            add_act(tr("ctx_add_math"), "ctx_add_math", None)
            add_act(tr("ctx_add_hist"), "ctx_add_hist", None)
            add_act(tr("ctx_add_merge"), "ctx_add_merge", None)
            add_act(tr("ctx_add_imgproc"), "ctx_add_imgproc", None)
            add_act(tr("ctx_add_imgsave"), "ctx_add_imgsave", None)
            add_act(tr("ctx_add_display"), "ctx_add_display", None)
            add_act(tr("ctx_add_alphabrush"), "ctx_add_alphabrush", None)
            add_act(tr("ctx_add_point_warp"), "ctx_add_point_warp", None)
        menu.exec(e.globalPos())
        self.update()

    def _sync_params(self) -> None:
        ed = self._ctrl.editor
        n = ed._by_id(ed.selected_id) if ed.selected_id else None
        self._params.set_node(n)

    def _prompt_graph_note_text(self, title: str, initial: str) -> Tuple[str, bool]:
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        layout = QVBoxLayout(dlg)
        te = QTextEdit(dlg)
        te.setPlainText(initial)
        te.setMinimumSize(420, 220)
        layout.addWidget(te)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return "", False
        return te.toPlainText()[:GRAPH_NOTE_TEXT_MAX], True

    def _create_graph_note_at(self, gx: float, gy: float) -> None:
        text, ok = self._prompt_graph_note_text(tr("graph_note_dialog_new"), "")
        if ok:
            self._ctrl.editor.add_graph_note(gx, gy, text)

    def _edit_graph_note_by_id(self, nid: str) -> None:
        ed = self._ctrl.editor
        cur = ""
        for n in ed.graph_notes:
            if str(n.get("id", "")) == nid:
                cur = str(n.get("text", ""))
                break
        text, ok = self._prompt_graph_note_text(tr("graph_note_dialog_edit"), cur)
        if ok:
            ed.set_graph_note_text(nid, text)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mouseDoubleClickEvent(event)
            return
        ed = self._ctrl.editor
        pos = (int(event.position().x()), int(event.position().y()))
        if not ed.contains_screen(pos):
            super().mouseDoubleClickEvent(event)
            return
        mx, my = ed.global_to_local(float(pos[0]), float(pos[1]))
        if ed.hit_test_port(mx, my) or ed.hit_test_body(mx, my):
            super().mouseDoubleClickEvent(event)
            return
        if ed.hit_test_connection(mx, my) is not None:
            super().mouseDoubleClickEvent(event)
            return
        if ed.hit_test_note_resize(mx, my):
            super().mouseDoubleClickEvent(event)
            return
        gid_dbl = ed.hit_test_group(mx, my)
        if gid_dbl is not None:
            ed.toggle_graph_group_collapsed(gid_dbl)
            self.update()
            event.accept()
            return
        nid = ed.hit_test_note(mx, my)
        if nid:
            self._edit_graph_note_by_id(nid)
            self.update()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = (int(event.position().x()), int(event.position().y()))
        ed = self._ctrl.editor
        if event.button() == Qt.MouseButton.MiddleButton and ed.contains_screen(pos):
            ed._panning = True
            ed._pan_last = ed.global_to_local(float(pos[0]), float(pos[1]))
            event.accept()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if not ed.contains_screen(pos):
            ed.selected_ids.clear()
            ed.selected_connections.clear()
            ed.selected_note_ids.clear()
            ed.selected_group_ids.clear()
            ed._sync_selected_id()
            ed.wire_from = None
            ed.marquee_active = False
            self._sync_params()
            self.update()
            return
        mx, my = ed.global_to_local(float(pos[0]), float(pos[1]))
        mods = event.modifiers()
        ctrl = bool(
            mods
            & (
                Qt.KeyboardModifier.ControlModifier
                | Qt.KeyboardModifier.MetaModifier
            )
        )
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        additive_pick = ctrl or shift

        ph = ed.hit_test_port(mx, my)
        if ph:
            ed.resizing_note_id = None
            ed.selected_note_ids.clear()
            ed.dragging_note_id = None
            ed._drag_note_grab_graph = None
            ed._drag_note_origins = None
            ed.selected_connections.clear()
            ed.dragging_group_id = None
            ed._drag_group_grab_graph = None
            ed._drag_group_origins = None
            ed._drag_group_note_origins = None
            ed._drag_group_compact0 = None
            node, pname, kind = ph
            if kind == "out":
                ed.wire_from = (node, pname)
            elif kind == "in" and ed.wire_from:
                src, sport = ed.wire_from
                ed.try_connect(src, sport, node, pname)
                ed.wire_from = None
            ed.marquee_active = False
        else:
            ch = ed.hit_test_connection(mx, my)
            if ch is not None:
                ed.resizing_note_id = None
                ed.selected_note_ids.clear()
                ed.dragging_note_id = None
                ed._drag_note_grab_graph = None
                ed._drag_note_origins = None
                ed.marquee_active = False
                ed.wire_from = None
                ed.dragging_id = None
                ed._drag_grab_graph = None
                ed._drag_origins = None
                ed.dragging_group_id = None
                ed._drag_group_grab_graph = None
                ed._drag_group_origins = None
                ed._drag_group_note_origins = None
                ed._drag_group_compact0 = None
                if ctrl:
                    if ch in ed.selected_connections:
                        ed.selected_connections.discard(ch)
                    else:
                        ed.selected_connections.add(ch)
                elif shift:
                    ed.selected_connections.add(ch)
                else:
                    ed.selected_connections = {ch}
                if not additive_pick:
                    ed.selected_ids.clear()
                    ed.selected_group_ids.clear()
                    ed._sync_selected_id()
            else:
                ed.selected_connections.clear()
            body = ed.hit_test_body(mx, my)
            gh = None if body is not None else ed.hit_test_group(mx, my)
            if body:
                ed.resizing_note_id = None
                ed.marquee_active = False
                ed.dragging_group_id = None
                ed._drag_group_grab_graph = None
                ed._drag_group_origins = None
                ed._drag_group_note_origins = None
                ed._drag_group_compact0 = None
                if ctrl:
                    if body.id in ed.selected_ids:
                        ed.selected_ids.discard(body.id)
                    else:
                        ed.selected_ids.add(body.id)
                    ed.selected_group_ids.clear()
                elif shift:
                    ed.selected_ids.add(body.id)
                    ed.selected_group_ids.clear()
                elif body.id in ed.selected_ids:
                    # Уже в мультивыделении: не сбрасывать в один узел — можно тянуть группу ЛКМ без Shift.
                    pass
                else:
                    ed.selected_ids = {body.id}
                    ed.selected_note_ids.clear()
                    ed.selected_group_ids.clear()
                ed._sync_selected_id()
                ed.wire_from = None
                if body.id in ed.selected_ids:
                    ed._checkpoint_before_mutation(
                        UndoScope(
                            full=False,
                            node_ids=set(ed.selected_ids),
                            positions_only=True,
                            positions_note_ids=(
                                set(ed.selected_note_ids)
                                if ed.selected_note_ids
                                else None
                            ),
                        )
                    )
                    ed.dragging_id = body.id
                    gx, gy = ed.screen_to_graph(mx, my)
                    bx, by = ed.positions[body.id]
                    ed.drag_offset = (gx - bx, gy - by)
                    ed._drag_grab_graph = (gx, gy)
                    ed._drag_origins = {
                        nid: tuple(ed.positions[nid]) for nid in ed.selected_ids
                    }
                    if ed.selected_note_ids:
                        ed._drag_note_grab_graph = (gx, gy)
                        pmap = ed._graph_note_positions_map()
                        ed._drag_note_origins = {
                            i: pmap[i]
                            for i in ed.selected_note_ids
                            if i in pmap
                        }
                        ed.dragging_note_id = next(iter(ed.selected_note_ids))
                    else:
                        ed.dragging_note_id = None
                        ed._drag_note_grab_graph = None
                        ed._drag_note_origins = None
                else:
                    ed.dragging_id = None
                    ed._drag_grab_graph = None
                    ed._drag_origins = None
                    ed.dragging_note_id = None
                    ed._drag_note_grab_graph = None
                    ed._drag_note_origins = None
            elif gh is not None:
                ed.resizing_note_id = None
                ed.marquee_active = False
                ed.wire_from = None
                ed.selected_connections.clear()
                ed.dragging_id = None
                ed._drag_grab_graph = None
                ed._drag_origins = None
                ed.dragging_note_id = None
                ed._drag_note_grab_graph = None
                ed._drag_note_origins = None
                if ctrl:
                    if gh in ed.selected_group_ids:
                        ed.selected_group_ids.discard(gh)
                    else:
                        ed.selected_group_ids.add(gh)
                elif shift:
                    ed.selected_group_ids.add(gh)
                else:
                    ed.selected_group_ids = {gh}
                ed.selected_ids.clear()
                ed.selected_note_ids.clear()
                ed._sync_selected_id()
                g = ed._group_by_id(gh)
                if g is not None and gh in ed.selected_group_ids:
                    ed._checkpoint_before_mutation(
                        UndoScope(full=False, groups_full=True)
                    )
                    ed.dragging_group_id = gh
                    gx_g, gy_g = ed.screen_to_graph(mx, my)
                    ed._drag_group_grab_graph = (gx_g, gy_g)
                    ed._drag_group_origins = {
                        str(nid): tuple(ed.positions[str(nid)])
                        for nid in g.get("node_ids", [])
                        if str(nid) in ed.positions
                    }
                    ed._drag_group_note_origins = {}
                    if not g.get("collapsed"):
                        for nnid in g.get("note_ids", []):
                            nd = ed._graph_note_dict(str(nnid))
                            if nd is not None:
                                ed._drag_group_note_origins[str(nnid)] = (
                                    float(nd.get("x", 0.0)),
                                    float(nd.get("y", 0.0)),
                                )
                    if g.get("collapsed"):
                        ed._drag_group_compact0 = (
                            float(g.get("compact_x", 0.0)),
                            float(g.get("compact_y", 0.0)),
                        )
                    else:
                        ed._drag_group_compact0 = None
                else:
                    ed.dragging_group_id = None
                    ed._drag_group_grab_graph = None
                    ed._drag_group_origins = None
                    ed._drag_group_note_origins = None
                    ed._drag_group_compact0 = None
            else:
                nid_resize = ed.hit_test_note_resize(mx, my)
                if nid_resize is not None:
                    ed.wire_from = None
                    ed.dragging_id = None
                    ed._drag_grab_graph = None
                    ed._drag_origins = None
                    ed.marquee_active = False
                    ed.selected_connections.clear()
                    ed.selected_ids.clear()
                    ed._sync_selected_id()
                    ed.dragging_note_id = None
                    ed._drag_note_grab_graph = None
                    ed._drag_note_origins = None
                    ed._checkpoint_before_mutation(
                        UndoScope(full=False, notes_full=True)
                    )
                    ed.resizing_note_id = nid_resize
                    ed._resize_note_start_mx = float(mx)
                    w0 = GRAPH_NOTE_DEFAULT_WIDTH
                    for n in ed.graph_notes:
                        if str(n.get("id", "")) == nid_resize:
                            w0 = float(n.get("width", GRAPH_NOTE_DEFAULT_WIDTH))
                            break
                    ed._resize_note_start_width = max(GRAPH_NOTE_WIDTH_MIN, w0)
                else:
                    nid_note = ed.hit_test_note(mx, my)
                    if nid_note is not None:
                        ed.resizing_note_id = None
                        ed.wire_from = None
                        ed.marquee_active = False
                        ed.selected_connections.clear()
                        ed.dragging_group_id = None
                        ed._drag_group_grab_graph = None
                        ed._drag_group_origins = None
                        ed._drag_group_note_origins = None
                        ed._drag_group_compact0 = None
                        if ctrl:
                            if nid_note in ed.selected_note_ids:
                                ed.selected_note_ids.discard(nid_note)
                            else:
                                ed.selected_note_ids.add(nid_note)
                            ed.selected_group_ids.clear()
                        elif shift:
                            ed.selected_note_ids.add(nid_note)
                            ed.selected_group_ids.clear()
                        elif nid_note in ed.selected_note_ids:
                            pass
                        else:
                            ed.selected_ids.clear()
                            ed.selected_note_ids = {nid_note}
                            ed.selected_group_ids.clear()
                        ed._sync_selected_id()
                        if nid_note in ed.selected_note_ids:
                            if ed.selected_ids:
                                ed._checkpoint_before_mutation(
                                    UndoScope(
                                        full=False,
                                        node_ids=set(ed.selected_ids),
                                        positions_only=True,
                                        positions_note_ids=set(
                                            ed.selected_note_ids
                                        ),
                                    )
                                )
                            else:
                                ed._checkpoint_before_mutation(
                                    UndoScope(
                                        full=False,
                                        positions_only=True,
                                        positions_note_ids=set(
                                            ed.selected_note_ids
                                        ),
                                    )
                                )
                            gx, gy = ed.screen_to_graph(mx, my)
                            ed._drag_note_grab_graph = (gx, gy)
                            pmap = ed._graph_note_positions_map()
                            ed._drag_note_origins = {
                                i: pmap[i]
                                for i in ed.selected_note_ids
                                if i in pmap
                            }
                            ed.dragging_note_id = nid_note
                            if ed.selected_ids:
                                ed.dragging_id = next(iter(ed.selected_ids))
                                ed._drag_grab_graph = (gx, gy)
                                ed._drag_origins = {
                                    nid: tuple(ed.positions[nid])
                                    for nid in ed.selected_ids
                                    if nid in ed.positions
                                }
                            else:
                                ed.dragging_id = None
                                ed._drag_grab_graph = None
                                ed._drag_origins = None
                        else:
                            ed.dragging_note_id = None
                            ed._drag_note_grab_graph = None
                            ed._drag_note_origins = None
                            ed.dragging_id = None
                            ed._drag_grab_graph = None
                            ed._drag_origins = None
                    else:
                        ed.resizing_note_id = None
                        ed.wire_from = None
                        ed.dragging_id = None
                        ed._drag_grab_graph = None
                        ed._drag_origins = None
                        ed.dragging_note_id = None
                        ed._drag_note_grab_graph = None
                        ed._drag_note_origins = None
                        ed.marquee_active = True
                        ed.marquee_x0 = ed.marquee_x1 = mx
                        ed.marquee_y0 = ed.marquee_y1 = my
                        ed.marquee_additive = additive_pick
        self._sync_params()
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = (int(event.position().x()), int(event.position().y()))
        ed = self._ctrl.editor
        lx, ly = ed.global_to_local(float(pos[0]), float(pos[1]))
        ed.mouse = (int(lx), int(ly))
        if ed._panning and ed._pan_last is not None:
            lx0, ly0 = ed._pan_last
            ed.pan_x += lx - lx0
            ed.pan_y += ly - ly0
            ed._pan_last = (lx, ly)
        elif ed.dragging_group_id and ed._drag_group_grab_graph is not None:
            gx, gy = ed.screen_to_graph(lx, ly)
            gx0, gy0 = ed._drag_group_grab_graph
            dgx, dgy = gx - gx0, gy - gy0
            g = ed._group_by_id(ed.dragging_group_id or "")
            if g:
                if g.get("collapsed") and ed._drag_group_compact0 is not None:
                    ox, oy = ed._drag_group_compact0
                    g["compact_x"] = ox + dgx
                    g["compact_y"] = oy + dgy
                elif ed._drag_group_origins or ed._drag_group_note_origins:
                    if ed._drag_group_origins:
                        for nid, (ox, oy) in ed._drag_group_origins.items():
                            if nid in ed.positions:
                                ed.positions[nid] = (ox + dgx, oy + dgy)
                    if ed._drag_group_note_origins:
                        for nnid, (ox, oy) in ed._drag_group_note_origins.items():
                            nd = ed._graph_note_dict(nnid)
                            if nd is not None:
                                nd["x"] = ox + dgx
                                nd["y"] = oy + dgy
        elif ed.dragging_id and ed._drag_grab_graph and ed._drag_origins:
            gx, gy = ed.screen_to_graph(lx, ly)
            gx0, gy0 = ed._drag_grab_graph
            dgx, dgy = gx - gx0, gy - gy0
            for nid, (ox, oy) in ed._drag_origins.items():
                if nid in ed.positions:
                    ed.positions[nid] = (ox + dgx, oy + dgy)
            if ed._drag_note_origins is not None and ed._drag_note_grab_graph is not None:
                for note in ed.graph_notes:
                    nnid = str(note.get("id", ""))
                    if nnid in ed._drag_note_origins:
                        ox, oy = ed._drag_note_origins[nnid]
                        note["x"] = ox + dgx
                        note["y"] = oy + dgy
        elif ed.dragging_id:
            nid = ed.dragging_id
            node = ed._by_id(nid)
            if node:
                gx, gy = ed.screen_to_graph(lx, ly)
                ox, oy = ed.drag_offset
                ed.positions[nid] = (gx - ox, gy - oy)
        elif ed.resizing_note_id is not None:
            dw = (float(lx) - ed._resize_note_start_mx) / ed.zoom
            new_w = ed._resize_note_start_width + dw
            new_w = max(GRAPH_NOTE_WIDTH_MIN, min(GRAPH_NOTE_WIDTH_MAX, new_w))
            for note in ed.graph_notes:
                if str(note.get("id", "")) == ed.resizing_note_id:
                    note["width"] = new_w
                    break
        elif ed._drag_note_origins is not None and ed._drag_note_grab_graph is not None:
            gx, gy = ed.screen_to_graph(lx, ly)
            gx0, gy0 = ed._drag_note_grab_graph
            dgx, dgy = gx - gx0, gy - gy0
            for note in ed.graph_notes:
                nid = str(note.get("id", ""))
                if nid in ed._drag_note_origins:
                    ox, oy = ed._drag_note_origins[nid]
                    note["x"] = ox + dgx
                    note["y"] = oy + dgy
        if ed.marquee_active:
            ed.marquee_x1, ed.marquee_y1 = lx, ly
        if ed._panning:
            self.unsetCursor()
        elif ed.contains_screen(pos) and (
            ed.resizing_note_id is not None
            or (
                ed.dragging_id is None
                and ed._drag_note_origins is None
                and ed.marquee_active is False
                and ed.hit_test_note_resize(lx, ly)
            )
        ):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        else:
            self.unsetCursor()
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            ed = self._ctrl.editor
            if ed.marquee_active:
                w = abs(ed.marquee_x1 - ed.marquee_x0)
                h = abs(ed.marquee_y1 - ed.marquee_y0)
                if w < 3.0 and h < 3.0:
                    if not ed.marquee_additive:
                        ed.selected_ids.clear()
                        ed.selected_note_ids.clear()
                        ed.selected_group_ids.clear()
                        ed._sync_selected_id()
                else:
                    hits = ed.nodes_intersecting_marquee_screen(
                        ed.marquee_x0,
                        ed.marquee_y0,
                        ed.marquee_x1,
                        ed.marquee_y1,
                    )
                    hit_notes = ed.notes_intersecting_marquee_screen(
                        ed.marquee_x0,
                        ed.marquee_y0,
                        ed.marquee_x1,
                        ed.marquee_y1,
                    )
                    hit_groups = ed.groups_intersecting_marquee_screen(
                        ed.marquee_x0,
                        ed.marquee_y0,
                        ed.marquee_x1,
                        ed.marquee_y1,
                    )
                    if ed.marquee_additive:
                        ed.selected_ids |= hits
                        ed.selected_note_ids |= hit_notes
                        ed.selected_group_ids |= hit_groups
                    else:
                        ed.selected_ids = set(hits)
                        ed.selected_note_ids = set(hit_notes)
                        ed.selected_group_ids = hit_groups
                    ed._sync_selected_id()
                ed.marquee_active = False
                self._sync_params()
            ed.dragging_id = None
            ed._drag_grab_graph = None
            ed._drag_origins = None
            ed.dragging_note_id = None
            ed._drag_note_grab_graph = None
            ed._drag_note_origins = None
            ed.resizing_note_id = None
            ed.dragging_group_id = None
            ed._drag_group_grab_graph = None
            ed._drag_group_origins = None
            ed._drag_group_note_origins = None
            ed._drag_group_compact0 = None
        if event.button() == Qt.MouseButton.MiddleButton:
            self._ctrl.editor._panning = False
            self._ctrl.editor._pan_last = None
        self.update()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        fw = QApplication.focusWidget()
        if fw is not None and self._params.isAncestorOf(fw):
            return
        ed = self._ctrl.editor
        k = event.key()
        mods = event.modifiers()
        ctrl_or_cmd = bool(
            mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)
        )
        if k == Qt.Key.Key_Escape:
            ed.wire_from = None
        elif ctrl_or_cmd and k == Qt.Key.Key_C:
            ed.copy_selected_to_clipboard()
        elif ctrl_or_cmd and k == Qt.Key.Key_X:
            ed.cut_selected_to_clipboard()
        elif ctrl_or_cmd and k == Qt.Key.Key_V:
            mx, my = float(ed.mouse[0]), float(ed.mouse[1])
            gx, gy = ed.screen_to_graph(mx, my)
            ed.paste_from_clipboard(gx, gy)
        elif k == Qt.Key.Key_Delete:
            ed.delete_selected_connections()
            if ed.selected_group_ids:
                ed.history_begin_batch()
                for gid in list(ed.selected_group_ids):
                    ed.remove_graph_group(gid)
                ed.history_end_batch()
                ed.selected_group_ids.clear()
            if ed.selected_note_ids:
                ed.remove_graph_notes(set(ed.selected_note_ids))
            for nid in list(ed.selected_ids):
                n = ed._by_id(nid)
                if n:
                    ed.remove_node(n)
                else:
                    ed.selected_ids.discard(nid)
            ed._sync_selected_id()
        elif k == Qt.Key.Key_C and ed.selected_ids:
            for nid in list(ed.selected_ids):
                n = ed._by_id(nid)
                if n:
                    ed.clear_connections(n)
        elif k in (
            Qt.Key.Key_T,
            Qt.Key.Key_G,
            Qt.Key.Key_A,
            Qt.Key.Key_I,
            Qt.Key.Key_R,
            Qt.Key.Key_M,
            Qt.Key.Key_H,
            Qt.Key.Key_P,
            Qt.Key.Key_D,
            Qt.Key.Key_B,
        ):
            mx, my = float(ed.mouse[0]), float(ed.mouse[1])
            gx, gy = ed.screen_to_graph(mx, my)
            keymap = {
                Qt.Key.Key_T: "timer",
                Qt.Key.Key_G: "noise_source",
                Qt.Key.Key_A: "affine",
                Qt.Key.Key_I: "identity",
                Qt.Key.Key_R: "router",
                Qt.Key.Key_M: "math",
                Qt.Key.Key_H: "hist",
                Qt.Key.Key_P: "imgproc",
                Qt.Key.Key_D: "display",
                Qt.Key.Key_B: "merge",
            }
            self._ctrl.add_node_at(keymap[k], gx, gy)
        self._sync_params()
        self.update()


class NodeEditorMainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(tr("window_title"))
        self.resize(WIN_W, WIN_H)
        self._ctrl = EditorController(self)
        self._params = ParamsPanelQt()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._params)
        scroll.setMinimumWidth(280)
        self._preview = PreviewPanelQt(self._ctrl)
        self._preview.setMinimumWidth(200)
        self._graph = GraphPanelQt(self._ctrl, self._params)
        self._graph.setMinimumWidth(200)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._preview)
        splitter.addWidget(self._graph)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([PREVIEW_PANEL_W, 600, PARAM_PANEL_W])
        self.setCentralWidget(splitter)
        sb = QStatusBar(self)
        self.setStatusBar(sb)
        self._status_engine = QLabel("")
        self._status_stats = QLabel("")
        self._status_stats.setMinimumWidth(420)
        sb.addWidget(self._status_engine, 1)
        sb.addPermanentWidget(self._status_stats)
        self._subprocess_stats_window: deque = deque()
        self._build_menus()
        self._setup_shortcuts()
        self._ctrl.setup_default_graph()
        if _use_engine_subprocess():
            wp = EngineSubprocess()
            wp.start()
            self._ctrl.editor.attach_engine_subprocess(wp)
            self._ctrl.editor.flush_worker_graph()
        else:
            self._ctrl.editor.engine.start()
        self._params.param_about_to_change.connect(self._on_params_about_to_change)
        self._params.param_changed.connect(self._on_params_changed)
        self._params.preview_pick_requested.connect(self._on_preview_pick_requested)
        self._param_undo_batch_active = False
        self._param_undo_finish_timer = QTimer(self)
        self._param_undo_finish_timer.setSingleShot(True)
        self._param_undo_finish_timer.timeout.connect(self._finish_param_undo_batch)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(max(10, int(1000 / UI_REFRESH_HZ)))
        self._param_timer = QTimer(self)
        self._param_timer.setInterval(PARAM_SYNC_MS)
        self._param_timer.timeout.connect(self._sync_params_from_engine)
        self._param_timer.start()
        self._sync_graph_editor_palette()

    def _on_preview_pick_requested(self, node_id: str, key: str, enabled: bool) -> None:
        self._ctrl.preview_pick_target = (node_id, key) if enabled else None
        self._preview.update()

    def _cancel_preview_pick(self) -> None:
        self._ctrl.preview_pick_target = None
        self._params.cancel_preview_pick()
        self._preview.update()

    def _on_preview_color_picked(self, rgb: tuple[int, int, int]) -> None:
        tgt = self._ctrl.preview_pick_target
        if tgt is None:
            return
        node_id, key = tgt
        applied = self._params.apply_picked_preview_color(node_id, key, rgb)
        self._ctrl.preview_pick_target = None
        if applied:
            self._ctrl.editor.flush_worker_graph()
            self._graph.update()
        self._preview.update()

    def _pick_preview_background(self) -> None:
        ed = self._ctrl.editor
        r, g, b = ed.preview_background_rgb
        c = QColorDialog.getColor(
            QColor(int(r), int(g), int(b)),
            self,
            tr("dlg_preview_background"),
        )
        if not c.isValid():
            return
        ed._checkpoint_before_mutation()
        ed.preview_background_rgb = (c.red(), c.green(), c.blue())
        self._preview.update()

    @contextmanager
    def _graph_io_progress_scope(self, title_key: str):
        dlg = QProgressDialog(self)
        dlg.setWindowTitle(tr(title_key))
        dlg.setLabelText("")
        dlg.setRange(0, 0)
        dlg.setMinimumDuration(0)
        dlg.setCancelButton(None)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumWidth(400)
        dlg.show()

        def progress_cb(phase_key: str, cur: int, tot: int) -> None:
            dlg.setLabelText(tr(phase_key))
            if tot <= 0:
                dlg.setRange(0, 0)
                dlg.setValue(0)
            else:
                mx = max(1, tot)
                dlg.setRange(0, mx)
                dlg.setValue(min(max(0, cur), mx))
            QApplication.processEvents()

        try:
            yield progress_cb
        finally:
            dlg.reset()
            dlg.close()

    def schedule_graph_save_quick(self) -> None:
        ed = self._ctrl.editor
        p = getattr(ed, "graph_document_path", None)
        if p and str(p).strip():
            ap = os.path.normpath(os.path.abspath(str(p)))
            try:
                with self._graph_io_progress_scope("save_progress_title") as progress_cb:
                    save_graph_to_path(ed, ap, progress=progress_cb)
            except Exception as e:
                QMessageBox.warning(self, tr("save_error_title"), str(e))
        else:
            path = pick_save_graph_path(self, title_key="dlg_save_graph_as")
            if path:
                ap = os.path.normpath(os.path.abspath(path))
                try:
                    with self._graph_io_progress_scope("save_progress_title") as progress_cb:
                        save_graph_to_path(ed, ap, progress=progress_cb)
                except Exception as e:
                    QMessageBox.warning(self, tr("save_error_title"), str(e))

    def schedule_graph_save_save_as(self) -> None:
        path = pick_save_graph_path(self, title_key="dlg_save_graph_as")
        if path:
            ap = os.path.normpath(os.path.abspath(path))
            try:
                with self._graph_io_progress_scope("save_progress_title") as progress_cb:
                    save_graph_to_path(self._ctrl.editor, ap, progress=progress_cb)
            except Exception as e:
                QMessageBox.warning(self, tr("save_error_title"), str(e))

    def _sync_graph_editor_palette(self) -> None:
        self._ctrl.editor.set_graph_palette(
            "light" if effective_ui_palette_is_light() else "dark"
        )
        self._graph.update()

    def _setup_shortcuts(self) -> None:
        def esc():
            self._ctrl.editor.wire_from = None
            self._cancel_preview_pick()

        QShortcut(Qt.Key.Key_Escape, self, activated=esc)
        sc_save = QShortcut("Ctrl+S", self, activated=lambda: self._ctrl.run_action("save", (0, 0), None))
        sc_save_as = QShortcut(
            "Ctrl+Shift+S", self, activated=lambda: self._ctrl.run_action("save_as", (0, 0), None)
        )
        sc_load = QShortcut("Ctrl+O", self, activated=lambda: self._ctrl.run_action("load", (0, 0), None))
        sc_import = QShortcut(
            "Ctrl+Shift+O", self, activated=lambda: self._ctrl.run_action("import_graph", (0, 0), None)
        )
        sc_new = QShortcut("Ctrl+N", self, activated=lambda: self._ctrl.run_action("new_graph", (0, 0), None))
        sc_undo = QShortcut("Ctrl+Z", self, activated=self._undo)
        sc_redo = QShortcut("Ctrl+Y", self, activated=self._redo)
        sc_redo_alt = QShortcut("Ctrl+Shift+Z", self, activated=self._redo)
        for s in (sc_save, sc_save_as, sc_load, sc_import, sc_new, sc_undo, sc_redo, sc_redo_alt):
            s.setContext(Qt.ShortcutContext.WindowShortcut)

    def _build_menus(self) -> None:
        mb = self.menuBar()
        if mb is None:
            mb = QMenuBar(self)
            self.setMenuBar(mb)
        mb.clear()

        m_file = mb.addMenu(tr("menu_file"))
        m_file.addAction(tr("menu_new_graph"), lambda: self._ctrl.run_action("new_graph", (0, 0), None))
        m_file.addAction(tr("menu_save"), lambda: self._ctrl.run_action("save", (0, 0), None))
        m_file.addAction(tr("menu_save_as"), lambda: self._ctrl.run_action("save_as", (0, 0), None))
        m_file.addAction(tr("menu_load"), lambda: self._ctrl.run_action("load", (0, 0), None))
        m_file.addAction(tr("menu_import_graph"), lambda: self._ctrl.run_action("import_graph", (0, 0), None))
        m_file.addSeparator()
        self._menu_recent = QMenu(tr("menu_recent"), self)
        self._menu_recent.aboutToShow.connect(self._rebuild_recent_files_menu)
        m_file.addMenu(self._menu_recent)
        m_file.addSeparator()
        m_file.addAction(tr("menu_quit"), self.close)
        m_view = mb.addMenu(tr("menu_view"))
        m_view.addAction(tr("menu_pause_engine"), lambda: self._ctrl.run_action("toggle_engine", (0, 0), None))
        m_view.addAction(tr("menu_reset_graph_view"), lambda: self._ctrl.run_action("reset_graph", (0, 0), None))
        m_view.addAction(tr("menu_reset_preview"), lambda: self._ctrl.run_action("reset_preview", (0, 0), None))
        m_view.addAction(tr("menu_preview_background"), self._pick_preview_background)
        m_view.addAction(tr("menu_clear_port_data"), lambda: self._ctrl.run_action("clear_port_data", (0, 0), None))
        m_edit = mb.addMenu(tr("menu_edit"))
        m_edit.addAction(tr("menu_undo"), self._undo)
        m_edit.addAction(tr("menu_redo"), self._redo)
        m_edit.addSeparator()
        for title_key, kid in (
            ("menu_add_timer", "timer"),
            ("menu_add_sample_trigger", "sample_trigger"),
            ("menu_add_image_point_sampler", "image_point_sampler"),
            ("menu_add_noise_source", "noise_source"),
            ("menu_add_affine", "affine"),
            ("menu_add_identity", "identity"),
            ("menu_add_router", "router"),
            ("menu_add_math", "math"),
            ("menu_add_hist", "hist"),
            ("menu_add_alphabrush", "alphabrush"),
            ("menu_add_merge", "merge"),
            ("menu_add_imgproc", "imgproc"),
            ("menu_add_imgsave", "imgsave"),
            ("menu_add_display", "display"),
            ("menu_add_point_warp", "point_warp"),
        ):
            m_edit.addAction(tr(title_key), lambda k=kid: self._ctrl.run_action(f"add_{k}", (0, 0), None))
        m_edit.addSeparator()
        m_edit.addAction(tr("menu_copy"), self._copy_selected)
        m_edit.addAction(tr("menu_cut"), self._cut_selected)
        m_edit.addAction(tr("menu_paste"), self._paste_at_mouse)
        m_edit.addSeparator()
        m_edit.addAction(tr("menu_graph_group_selection"), self._graph_group_selection_menu)
        m_edit.addAction(tr("menu_graph_ungroup"), self._graph_ungroup_menu)
        m_edit.addAction(tr("menu_graph_toggle_collapsed"), self._graph_toggle_collapsed_menu)
        m_edit.addSeparator()
        m_edit.addAction(tr("menu_disconnect"), self._disconnect_selected)
        m_edit.addAction(tr("menu_delete"), self._delete_selected)
        m_settings = mb.addMenu(tr("menu_settings"))
        m_theme = m_settings.addMenu(tr("menu_color_theme"))
        self._act_theme_dark = QAction(tr("theme_dark"), self, checkable=True)
        self._act_theme_light = QAction(tr("theme_light"), self, checkable=True)
        self._act_theme_system = QAction(tr("theme_system"), self, checkable=True)
        self._theme_group = QActionGroup(self)
        self._theme_group.setExclusive(True)
        for a in (self._act_theme_dark, self._act_theme_light, self._act_theme_system):
            self._theme_group.addAction(a)
            m_theme.addAction(a)
        self._theme_group.triggered.connect(self._on_theme_group_triggered)
        m_lang = m_settings.addMenu(tr("menu_language"))
        self._act_lang_en = QAction(tr("lang_en"), self, checkable=True)
        self._act_lang_ru = QAction(tr("lang_ru"), self, checkable=True)
        self._lang_group = QActionGroup(self)
        self._lang_group.setExclusive(True)
        for a in (self._act_lang_en, self._act_lang_ru):
            self._lang_group.addAction(a)
            m_lang.addAction(a)
        self._lang_group.triggered.connect(self._on_language_group_triggered)
        m_compute = m_settings.addMenu(tr("menu_compute_device"))
        self._compute_group = QActionGroup(self)
        self._compute_group.setExclusive(True)
        self._compute_actions: Dict[str, QAction] = {}
        for dev_id, title in self._available_compute_device_actions():
            a = QAction(title, self, checkable=True)
            self._compute_group.addAction(a)
            self._compute_actions[dev_id] = a
            m_compute.addAction(a)
        self._compute_group.triggered.connect(self._on_compute_device_group_triggered)
        m_settings.addSeparator()
        m_settings.addAction(tr("menu_undo_limits"), self._show_undo_history_limits_dialog)

        m_help = mb.addMenu(tr("menu_help"))
        m_help.addAction(tr("menu_hotkeys"), self._show_help)
        self._sync_theme_menu_checks()
        self._sync_lang_menu_checks()
        self._sync_compute_device_menu_checks()

    def _available_compute_device_actions(self) -> List[Tuple[str, str]]:
        actions: List[Tuple[str, str]] = [
            ("auto", tr("compute_device_auto")),
            ("cpu", tr("compute_device_cpu")),
        ]
        try:
            import torch

            if bool(getattr(torch, "cuda", None)) and torch.cuda.is_available():
                for i in range(int(torch.cuda.device_count())):
                    try:
                        name = str(torch.cuda.get_device_name(i))
                    except Exception:
                        name = f"cuda:{i}"
                    actions.append((f"cuda:{i}", f"CUDA {i}: {name}"))
            if bool(getattr(torch, "xpu", None)) and torch.xpu.is_available():
                for i in range(int(torch.xpu.device_count())):
                    actions.append((f"xpu:{i}", f"XPU {i}"))
        except Exception:
            pass
        return actions

    @staticmethod
    def _short_path_for_menu(path: str, max_len: int = 72) -> str:
        if len(path) <= max_len:
            return path
        return "…" + path[-(max_len - 1) :]

    def _rebuild_recent_files_menu(self) -> None:
        from app_settings import get_recent_graph_paths

        prune_missing_recent_graph_paths()
        self._menu_recent.clear()
        paths = get_recent_graph_paths()
        if not paths:
            a = QAction(tr("recent_empty"), self)
            a.setEnabled(False)
            self._menu_recent.addAction(a)
        else:
            for p in paths:
                a = QAction(self._short_path_for_menu(p), self)
                a.setStatusTip(p)
                a.setToolTip(p)
                a.triggered.connect(lambda _checked=False, full=p: self._open_recent_graph(full))
                self._menu_recent.addAction(a)
        self._menu_recent.addSeparator()
        clear_a = QAction(tr("recent_clear"), self)
        clear_a.triggered.connect(self._clear_recent_files)
        self._menu_recent.addAction(clear_a)

    def _open_recent_graph(self, path: str) -> None:
        if not Path(path).is_file():
            QMessageBox.warning(
                self,
                tr("msg_file_not_found_title"),
                tr("msg_file_not_found_body", path=path),
            )
            prune_missing_recent_graph_paths()
            return
        self._ctrl.editor._checkpoint_before_mutation()
        try:
            with self._graph_io_progress_scope("load_progress_title") as progress_cb:
                load_graph_from_path(self._ctrl.editor, path, progress=progress_cb)
        except Exception as e:
            QMessageBox.warning(self, tr("load_error_title"), str(e))
            return
        self._ctrl.editor.flush_worker_graph()
        ed = self._ctrl.editor
        self._params.set_node(ed._by_id(ed.selected_id) if ed.selected_id else None)
        self._preview.update()
        self._graph.update()

    def _clear_recent_files(self) -> None:
        clear_recent_graph_paths()
        self._rebuild_recent_files_menu()

    def _on_theme_group_triggered(self, action: QAction) -> None:
        if action == self._act_theme_dark:
            self._set_application_theme("dark")
        elif action == self._act_theme_light:
            self._set_application_theme("light")
        elif action == self._act_theme_system:
            self._set_application_theme("system")

    def _set_application_theme(self, theme: str) -> None:
        if theme == get_ui_theme():
            apply_ui_theme(QApplication.instance())
            self._sync_graph_editor_palette()
            self._update_status_bar()
            return
        set_ui_theme(theme)
        apply_ui_theme(QApplication.instance())
        self._sync_graph_editor_palette()
        self._update_status_bar()

    def _sync_theme_menu_checks(self) -> None:
        self._theme_group.blockSignals(True)
        try:
            t = get_ui_theme()
            self._act_theme_dark.setChecked(t == "dark")
            self._act_theme_light.setChecked(t == "light")
            self._act_theme_system.setChecked(t == "system")
        finally:
            self._theme_group.blockSignals(False)

    def _on_language_group_triggered(self, action: QAction) -> None:
        if action == self._act_lang_en:
            self._set_ui_language("en")
        elif action == self._act_lang_ru:
            self._set_ui_language("ru")

    def _set_ui_language(self, lang: str) -> None:
        lang_n = "ru" if str(lang).lower().strip() == "ru" else "en"
        if get_ui_language() == lang_n:
            return
        set_ui_language(lang_n)
        self.setWindowTitle(tr("window_title"))
        self._build_menus()
        self._params.apply_i18n()
        self._update_status_bar()
        self._graph.update()

    def _sync_lang_menu_checks(self) -> None:
        self._lang_group.blockSignals(True)
        try:
            lg = get_ui_language()
            self._act_lang_en.setChecked(lg == "en")
            self._act_lang_ru.setChecked(lg == "ru")
        finally:
            self._lang_group.blockSignals(False)

    def _show_undo_history_limits_dialog(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("undo_limits_dialog_title"))
        root = QVBoxLayout(dlg)
        hint = QLabel(tr("undo_limits_hint"))
        hint.setWordWrap(True)
        root.addWidget(hint)
        form = QFormLayout()
        sp_steps = QSpinBox(dlg)
        sp_steps.setRange(0, 10_000_000)
        sp_steps.setSpecialValueText(tr("undo_limits_unlimited"))
        sp_steps.setValue(self._ctrl.editor.get_undo_max_steps())
        sp_steps.setToolTip(tr("undo_limits_max_steps_tip"))
        form.addRow(tr("undo_limits_max_steps"), sp_steps)
        sp_mb = QDoubleSpinBox(dlg)
        sp_mb.setRange(0.0, 262144.0)
        sp_mb.setDecimals(1)
        sp_mb.setSingleStep(32.0)
        sp_mb.setSpecialValueText(tr("undo_limits_unlimited"))
        sp_mb.setValue(max(0.0, self._ctrl.editor.get_undo_max_memory_mb()))
        sp_mb.setToolTip(tr("undo_limits_max_mb_tip"))
        form.addRow(tr("undo_limits_max_mb"), sp_mb)
        root.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        root.addWidget(buttons)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._ctrl.editor.set_undo_limits(
            int(sp_steps.value()), float(sp_mb.value())
        )
        self._ctrl.editor.trim_undo_to_current_settings()

    def _on_compute_device_group_triggered(self, action: QAction) -> None:
        for dev_id, act in self._compute_actions.items():
            if act == action:
                set_compute_device(dev_id)
                return

    def _sync_compute_device_menu_checks(self) -> None:
        self._compute_group.blockSignals(True)
        try:
            selected = get_compute_device()
            if selected not in self._compute_actions:
                selected = "auto"
            for dev_id, act in self._compute_actions.items():
                act.setChecked(dev_id == selected)
        finally:
            self._compute_group.blockSignals(False)

    def _disconnect_selected(self) -> None:
        ed = self._ctrl.editor
        ed.history_begin_batch()
        for nid in list(ed.selected_ids):
            n = ed._by_id(nid)
            if n:
                ed.clear_connections(n)
        ed.history_end_batch()

    def _copy_selected(self) -> None:
        self._ctrl.editor.copy_selected_to_clipboard()

    def _cut_selected(self) -> None:
        ed = self._ctrl.editor
        ed.cut_selected_to_clipboard()
        self._params.set_node(ed._by_id(ed.selected_id) if ed.selected_id else None)

    def _paste_at_mouse(self) -> None:
        ed = self._ctrl.editor
        mx, my = float(ed.mouse[0]), float(ed.mouse[1])
        gx, gy = ed.screen_to_graph(mx, my)
        ed.paste_from_clipboard(gx, gy)
        self._params.set_node(ed._by_id(ed.selected_id) if ed.selected_id else None)

    def _graph_group_selection_menu(self) -> None:
        ed = self._ctrl.editor
        ed.create_graph_group_from_selection()
        self._graph.update()
        self._params.set_node(ed._by_id(ed.selected_id) if ed.selected_id else None)

    def _graph_ungroup_menu(self) -> None:
        ed = self._ctrl.editor
        ed.history_begin_batch()
        try:
            for gid in list(ed.selected_group_ids):
                ed.remove_graph_group(gid)
        finally:
            ed.history_end_batch()
        self._graph.update()
        self._params.set_node(ed._by_id(ed.selected_id) if ed.selected_id else None)

    def _graph_toggle_collapsed_menu(self) -> None:
        ed = self._ctrl.editor
        ed.history_begin_batch()
        try:
            for gid in list(ed.selected_group_ids):
                ed.toggle_graph_group_collapsed(gid)
        finally:
            ed.history_end_batch()
        self._graph.update()

    def _delete_selected(self) -> None:
        ed = self._ctrl.editor
        ed.history_begin_batch()
        for gid in list(ed.selected_group_ids):
            ed.remove_graph_group(gid)
        if ed.selected_note_ids:
            ed.remove_graph_notes(set(ed.selected_note_ids))
        for nid in list(ed.selected_ids):
            n = ed._by_id(nid)
            if n:
                ed.remove_node(n)
            else:
                ed.selected_ids.discard(nid)
        ed.history_end_batch()
        ed._sync_selected_id()
        self._params.set_node(ed._by_id(ed.selected_id) if ed.selected_id else None)

    def _show_help(self) -> None:
        QMessageBox.information(
            self,
            tr("menu_hotkeys"),
            tr("help_body"),
        )

    def _undo(self) -> None:
        self._finish_param_undo_batch()
        ed = self._ctrl.editor
        if ed.history_undo():
            self._params.set_node(ed._by_id(ed.selected_id) if ed.selected_id else None)
            self._preview.update()
            self._graph.update()

    def _redo(self) -> None:
        self._finish_param_undo_batch()
        ed = self._ctrl.editor
        if ed.history_redo():
            self._params.set_node(ed._by_id(ed.selected_id) if ed.selected_id else None)
            self._preview.update()
            self._graph.update()

    def _finish_param_undo_batch(self) -> None:
        if not self._param_undo_batch_active:
            return
        self._ctrl.editor.history_end_batch()
        self._param_undo_batch_active = False

    def _on_params_about_to_change(self) -> None:
        if not self._param_undo_batch_active:
            ed = self._ctrl.editor
            n = self._params.current_node()
            if n is not None:
                ed._checkpoint_before_mutation(
                    UndoScope(full=False, node_ids={n.id})
                )
            else:
                ed._checkpoint_before_mutation()
            ed.history_begin_batch()
            self._param_undo_batch_active = True
        # Рестарт таймера: пачка правок параметров завершится после короткой паузы.
        self._param_undo_finish_timer.start(250)

    def _on_params_changed(self) -> None:
        self._ctrl.mark_worker_graph_dirty()
        # Продолжаем coalesce для частых valueChanged (slider/spinbox/typing).
        self._param_undo_finish_timer.start(250)

    def _tick(self) -> None:
        self._ctrl.editor.flush_worker_graph()
        ed = self._ctrl.editor
        n = ed._by_id(ed.selected_id) if ed.selected_id else None
        if self._params.current_node() is not n:
            self._params.set_node(n)
        self._update_status_bar()
        self._preview.update()
        self._graph.update()

    def _update_status_bar(self) -> None:
        ed = self._ctrl.editor
        now = time.monotonic()
        max_ms = 0.0
        max_pk = 0
        max_pt = 0
        if ed.engine_subprocess is not None:
            wp = ed.engine_subprocess
            while True:
                s = wp.drain_engine_stats()
                if s is None:
                    break
                self._subprocess_stats_window.append(
                    (
                        float(s.get("t", now)),
                        float(s.get("tick_ms", 0.0)),
                        int(s.get("packets", 0)),
                        int(s.get("points", 0)),
                    )
                )
            w = self._subprocess_stats_window
            while w and now - w[0][0] > 2.5:
                w.popleft()
            cut = now - 1.0
            for t, ms, pk, pt in w:
                if t >= cut:
                    max_ms = max(max_ms, ms)
                    max_pk = max(max_pk, pk)
                    max_pt = max(max_pt, pt)
            if not wp.is_alive():
                engine_line = tr("status_engine_subprocess_dead")
                sk = "dead"
            elif wp.is_subprocess_paused_mirror():
                engine_line = tr("status_engine_line_paused_subprocess")
                sk = "paused"
            else:
                engine_line = tr("status_engine_line_running_subprocess")
                sk = "running_subprocess"
        else:
            eng = ed.engine
            max_ms, max_pk, max_pt = eng.get_tick_peaks(1.0)
            if not eng.running:
                engine_line = tr("status_engine_line_stopped")
                sk = "stopped"
            elif eng.is_paused():
                engine_line = tr("status_engine_line_paused")
                sk = "paused"
            else:
                engine_line = tr("status_engine_line_running")
                sk = "running"
        self._status_engine.setText(engine_line)
        self._set_status_engine_indicator(sk)
        self._status_stats.setText(
            tr("status_bar_stats", ms=max_ms, packets=max_pk, points=max_pt)
        )

    def _set_status_engine_indicator(self, kind: str) -> None:
        """Цвет текста и полоска слева по состоянию движка (учёт светлой/тёмной темы)."""
        light = effective_ui_palette_is_light()
        if kind == "running":
            fg = "#1b5e20" if light else "#a5d6a7"
        elif kind == "running_subprocess":
            fg = "#006064" if light else "#80deea"
        elif kind == "paused":
            fg = "#e65100" if light else "#ffcc80"
        elif kind == "stopped":
            fg = "#616161" if light else "#9e9e9e"
        elif kind == "dead":
            fg = "#b71c1c" if light else "#ef5350"
        else:
            fg = "#616161" if light else "#9e9e9e"
        self._status_engine.setStyleSheet(
            "QLabel { color: %s; font-weight: 600; border-left: 5px solid %s; "
            "padding-left: 8px; margin-left: 2px; }" % (fg, fg)
        )

    def _sync_params_from_engine(self) -> None:
        """Редко подтягиваем значения с узла (движок в фоне), без тяжёлого опроса каждый кадр."""
        ed = self._ctrl.editor
        n = ed._by_id(ed.selected_id) if ed.selected_id else None
        if self._params.current_node() is n and n is not None:
            self._params.sync_from_node()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._finish_param_undo_batch()
        ed = self._ctrl.editor
        if ed.engine_subprocess is not None:
            ed.engine_subprocess.stop()
            ed.engine_subprocess = None
        else:
            ed.engine.stop()
        for n in list(self._ctrl.editor.engine.nodes):
            if isinstance(n, TimerSourceNode):
                n.stop()
        self._timer.stop()
        self._param_timer.stop()
        super().closeEvent(event)


def _apply_light_theme(app: QApplication) -> None:
    """Светлая тема (Fusion + палитра)."""
    app.setStyle("Fusion")
    pal = QPalette()
    c_window = QColor(240, 240, 242)
    c_base = QColor(255, 255, 255)
    c_alt = QColor(233, 235, 240)
    c_text = QColor(30, 32, 38)
    c_dim = QColor(110, 114, 125)
    c_btn = QColor(225, 228, 235)
    c_highlight = QColor(64, 128, 200)
    c_link = QColor(26, 90, 168)

    pal.setColor(QPalette.ColorRole.Window, c_window)
    pal.setColor(QPalette.ColorRole.WindowText, c_text)
    pal.setColor(QPalette.ColorRole.Base, c_base)
    pal.setColor(QPalette.ColorRole.AlternateBase, c_alt)
    pal.setColor(QPalette.ColorRole.ToolTipBase, c_alt)
    pal.setColor(QPalette.ColorRole.ToolTipText, c_text)
    pal.setColor(QPalette.ColorRole.Text, c_text)
    pal.setColor(QPalette.ColorRole.PlaceholderText, c_dim)
    pal.setColor(QPalette.ColorRole.Button, c_btn)
    pal.setColor(QPalette.ColorRole.ButtonText, c_text)
    pal.setColor(QPalette.ColorRole.BrightText, QColor(200, 40, 40))
    pal.setColor(QPalette.ColorRole.Link, c_link)
    pal.setColor(QPalette.ColorRole.Highlight, c_highlight)
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    pal.setColor(QPalette.ColorRole.Light, QColor(255, 255, 255))
    pal.setColor(QPalette.ColorRole.Midlight, QColor(215, 218, 226))
    pal.setColor(QPalette.ColorRole.Dark, QColor(160, 164, 175))
    pal.setColor(QPalette.ColorRole.Mid, QColor(190, 193, 202))
    pal.setColor(QPalette.ColorRole.Shadow, QColor(140, 144, 155))

    dis = QPalette.ColorGroup.Disabled
    pal.setColor(dis, QPalette.ColorRole.WindowText, c_dim)
    pal.setColor(dis, QPalette.ColorRole.Text, c_dim)
    pal.setColor(dis, QPalette.ColorRole.ButtonText, c_dim)
    pal.setColor(dis, QPalette.ColorRole.Highlight, QColor(180, 200, 230))
    pal.setColor(dis, QPalette.ColorRole.HighlightedText, c_dim)

    app.setPalette(pal)


def effective_ui_palette_is_light() -> bool:
    """Светлая ли эффективная палитра UI с учётом режима «как в системе»."""
    t = get_ui_theme()
    if t == "light":
        return True
    if t == "dark":
        return False
    app = QApplication.instance()
    if app is not None:
        try:
            from PySide6.QtCore import Qt

            scheme = app.styleHints().colorScheme()
            if scheme == Qt.ColorScheme.Light:
                return True
            if scheme == Qt.ColorScheme.Dark:
                return False
        except Exception:
            pass
    return False


def _apply_system_theme(app: QApplication) -> None:
    """Подобрать палитру по Qt ColorScheme (светлая/тёмная), иначе — как тёмная."""
    app.setStyle("Fusion")
    try:
        from PySide6.QtCore import Qt

        scheme = app.styleHints().colorScheme()
        if scheme == Qt.ColorScheme.Light:
            _apply_light_theme(app)
            return
        if scheme == Qt.ColorScheme.Dark:
            _apply_dark_theme(app)
            return
    except Exception:
        pass
    _apply_dark_theme(app)


def apply_ui_theme(app: Optional[QApplication], theme: Optional[str] = None) -> None:
    if app is None:
        return
    t = (theme or get_ui_theme()).lower().strip()
    if t == "light":
        _apply_light_theme(app)
    elif t == "system":
        _apply_system_theme(app)
    else:
        _apply_dark_theme(app)


def _apply_dark_theme(app: QApplication) -> None:
    """Тёмная тема по умолчанию (Fusion + палитра)."""
    app.setStyle("Fusion")
    pal = QPalette()
    c_window = QColor(45, 46, 48)
    c_base = QColor(30, 31, 34)
    c_alt = QColor(42, 43, 46)
    c_text = QColor(228, 230, 235)
    c_dim = QColor(150, 154, 165)
    c_btn = QColor(55, 58, 64)
    c_highlight = QColor(64, 128, 200)
    c_link = QColor(110, 168, 230)

    pal.setColor(QPalette.ColorRole.Window, c_window)
    pal.setColor(QPalette.ColorRole.WindowText, c_text)
    pal.setColor(QPalette.ColorRole.Base, c_base)
    pal.setColor(QPalette.ColorRole.AlternateBase, c_alt)
    pal.setColor(QPalette.ColorRole.ToolTipBase, c_alt)
    pal.setColor(QPalette.ColorRole.ToolTipText, c_text)
    pal.setColor(QPalette.ColorRole.Text, c_text)
    pal.setColor(QPalette.ColorRole.PlaceholderText, c_dim)
    pal.setColor(QPalette.ColorRole.Button, c_btn)
    pal.setColor(QPalette.ColorRole.ButtonText, c_text)
    pal.setColor(QPalette.ColorRole.BrightText, QColor(255, 100, 100))
    pal.setColor(QPalette.ColorRole.Link, c_link)
    pal.setColor(QPalette.ColorRole.Highlight, c_highlight)
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    pal.setColor(QPalette.ColorRole.Light, c_alt)
    pal.setColor(QPalette.ColorRole.Midlight, c_btn)
    pal.setColor(QPalette.ColorRole.Dark, QColor(22, 23, 26))
    pal.setColor(QPalette.ColorRole.Mid, QColor(60, 62, 68))
    pal.setColor(QPalette.ColorRole.Shadow, QColor(12, 13, 15))

    dis = QPalette.ColorGroup.Disabled
    pal.setColor(dis, QPalette.ColorRole.WindowText, c_dim)
    pal.setColor(dis, QPalette.ColorRole.Text, c_dim)
    pal.setColor(dis, QPalette.ColorRole.ButtonText, c_dim)
    pal.setColor(dis, QPalette.ColorRole.Highlight, QColor(70, 70, 75))
    pal.setColor(dis, QPalette.ColorRole.HighlightedText, c_dim)

    app.setPalette(pal)


def run_node_editor_app() -> None:
    app = QApplication([])
    apply_ui_theme(app)
    win = NodeEditorMainWindow()
    win.show()
    app.exec()
