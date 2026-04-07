# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

from __future__ import annotations

import base64
import gzip
import threading
from typing import Any, Dict, Optional, Tuple

import math

import numpy as np

from i18n import tr
from .bound_image import BoundGrayscaleImage
from .node import Node


try:
    import numba
except ImportError:
    numba = None

def _clamp_f32(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(x, lo, hi)


if numba is not None:

    @numba.njit(cache=True, fastmath=True)
    def _numba_apply_brush_delta_alpha(
        delta_alpha: np.ndarray,
        ix0: int,
        iy0: int,
        radius: int,
        sign: float,
        strength: float,
        falloff_mode: int,
    ) -> None:
        """
        falloff_mode: 0 linear, 1 smooth
        radius: в индексах ячеек (>=1)
        """
        h = delta_alpha.shape[0]
        w = delta_alpha.shape[1]
        r2 = float(radius * radius)
        y_start = iy0 - radius
        if y_start < 0:
            y_start = 0
        y_end = iy0 + radius
        if y_end >= h:
            y_end = h - 1
        x_start = ix0 - radius
        if x_start < 0:
            x_start = 0
        x_end = ix0 + radius
        if x_end >= w:
            x_end = w - 1

        inv_r = 1.0 / float(radius)
        for jy in range(y_start, y_end + 1):
            dy = float(jy - iy0)
            for jx in range(x_start, x_end + 1):
                dx = float(jx - ix0)
                d2 = dx * dx + dy * dy
                if d2 > r2:
                    continue
                d = math.sqrt(d2)
                t = d * inv_r
                if t >= 1.0:
                    continue
                if falloff_mode == 1:
                    v = 1.0 - t
                    wgt = v * v
                else:
                    wgt = 1.0 - t
                nv = float(delta_alpha[jy, jx]) + sign * strength * wgt
                if nv < -1.0:
                    nv = -1.0
                elif nv > 1.0:
                    nv = 1.0
                delta_alpha[jy, jx] = nv


    @numba.njit(cache=True, fastmath=True)
    def _numba_resample_alpha_grayscale(
        in_vals_u8: np.ndarray,
        out_alpha_f32: np.ndarray,
        in_x0: float,
        in_x1: float,
        in_y0: float,
        in_y1: float,
        out_x0: float,
        out_x1: float,
        out_y0: float,
        out_y1: float,
    ) -> None:
        iny = in_vals_u8.shape[0]
        inx = in_vals_u8.shape[1]
        outy = out_alpha_f32.shape[0]
        outx = out_alpha_f32.shape[1]

        inv_in_dx = float(inx) / (in_x1 - in_x0)
        inv_in_dy = float(iny) / (in_y1 - in_y0)
        out_dx = (out_x1 - out_x0) / float(outx)
        out_dy = (out_y1 - out_y0) / float(outy)

        for jy in range(outy):
            py = out_y0 + (float(jy) + 0.5) * out_dy
            if py < in_y0 or py >= in_y1:
                continue
            iy = int(math.floor((py - in_y0) * inv_in_dy))
            if iy < 0:
                iy = 0
            elif iy >= iny:
                iy = iny - 1
            for ix_out in range(outx):
                px = out_x0 + (float(ix_out) + 0.5) * out_dx
                if px < in_x0 or px >= in_x1:
                    continue
                ix = int(math.floor((px - in_x0) * inv_in_dx))
                if ix < 0:
                    ix = 0
                elif ix >= inx:
                    ix = inx - 1
                out_alpha_f32[jy, ix_out] = float(in_vals_u8[iy, ix]) / 255.0


    @numba.njit(cache=True, fastmath=True)
    def _numba_resample_alpha_rgb(
        in_vals_u8: np.ndarray,
        in_rgb_u8: np.ndarray,
        out_alpha_f32: np.ndarray,
        out_rgb_u8: np.ndarray,
        in_x0: float,
        in_x1: float,
        in_y0: float,
        in_y1: float,
        out_x0: float,
        out_x1: float,
        out_y0: float,
        out_y1: float,
    ) -> None:
        iny = in_vals_u8.shape[0]
        inx = in_vals_u8.shape[1]
        outy = out_alpha_f32.shape[0]
        outx = out_alpha_f32.shape[1]

        inv_in_dx = float(inx) / (in_x1 - in_x0)
        inv_in_dy = float(iny) / (in_y1 - in_y0)
        out_dx = (out_x1 - out_x0) / float(outx)
        out_dy = (out_y1 - out_y0) / float(outy)

        for jy in range(outy):
            py = out_y0 + (float(jy) + 0.5) * out_dy
            if py < in_y0 or py >= in_y1:
                continue
            iy = int(math.floor((py - in_y0) * inv_in_dy))
            if iy < 0:
                iy = 0
            elif iy >= iny:
                iy = iny - 1
            for ix_out in range(outx):
                px = out_x0 + (float(ix_out) + 0.5) * out_dx
                if px < in_x0 or px >= in_x1:
                    continue
                ix = int(math.floor((px - in_x0) * inv_in_dx))
                if ix < 0:
                    ix = 0
                elif ix >= inx:
                    ix = inx - 1
                out_alpha_f32[jy, ix_out] = float(in_vals_u8[iy, ix]) / 255.0
                out_rgb_u8[jy, ix_out, 0] = in_rgb_u8[iy, ix, 0]
                out_rgb_u8[jy, ix_out, 1] = in_rgb_u8[iy, ix, 1]
                out_rgb_u8[jy, ix_out, 2] = in_rgb_u8[iy, ix, 2]


class AlphaChannelBrushNode(Node):
    """
    Редактируемый "дельта" буфер для альфа-канала на сетке (как у Hist):

    - Узел хранит delta_alpha на сетке x_range/y_range × x_bins/y_bins.
    - ЛКМ: delta уменьшает, ПКМ: delta увеличивает (по параметру lmb_more_transparent).
    - При приходе входного BoundGrayscaleImage delta пересемплируется на сетку входа.
    - Выход: alpha_out = clip(alpha_in + delta_resampled, 0..1) в исходном размере/домене входа.
    """

    _DELTA_SCALE = 127.0  # совместимость с сохранёнными graph4.json

    def __init__(self, queue_size: int = 1000, name: Optional[str] = None) -> None:
        super().__init__(
            input_ports=["image"],
            output_ports=["image"],
            queue_size=queue_size,
            name=name,
        )

        self.params = {
            "x_range": (0.0, 1.0),
            "y_range": (0.0, 1.0),
            "x_bins": 10,
            "y_bins": 10,
            "brush_radius_px": 2,  # радиус кисти в индексах сетки (ячейки)
            "brush_strength": 0.25,  # прирост delta в "alpha-единицах"
            "lmb_more_transparent": True,
            "falloff_mode": "linear",
        }

        self._lock = threading.RLock()

        # delta_alpha: (y_bins, x_bins) float32 в диапазоне [-1..1]
        self._delta_alpha: Optional[np.ndarray] = None
        self._delta_bins_sig: Optional[Tuple[int, int]] = None

        self._last_input: Optional[BoundGrayscaleImage] = None

    def get_editor_hint(self) -> Optional[str]:
        return tr("node_alpha_brush_hint")

    def get_param_choices(self, name: str) -> Optional[list[Any]]:
        if name == "falloff_mode":
            return [
                ("linear", tr("node_alpha_brush_choice_linear")),
                ("smooth", tr("node_alpha_brush_choice_smooth")),
            ]
        return None

    def get_param_slider_range(self, name: str) -> Optional[Tuple[float, float]]:
        if name == "brush_strength":
            return (0.0, 1.0)
        if name == "brush_radius_px":
            return (1.0, 512.0)
        return None

    def _domain_and_bins(self) -> Optional[Tuple[float, float, float, float, int, int]]:
        xr = self.get_param("x_range", (0.0, 1.0))
        yr = self.get_param("y_range", (0.0, 1.0))
        x0, x1 = float(xr[0]), float(xr[1])
        y0, y1 = float(yr[0]), float(yr[1])
        xb = int(self.get_param("x_bins", 10))
        yb = int(self.get_param("y_bins", 10))
        if xb < 1 or yb < 1 or x1 <= x0 or y1 <= y0:
            return None
        return x0, x1, y0, y1, xb, yb

    def _ensure_delta_bins_locked(self) -> bool:
        info = self._domain_and_bins()
        if info is None:
            return False
        _x0, _x1, _y0, _y1, xb, yb = info
        sig = (xb, yb)
        if self._delta_alpha is None or self._delta_bins_sig != sig:
            # При изменении разрешения сетки нет консистентного отображения старой дельты,
            # поэтому просто обнуляем буфер.
            self._delta_alpha = np.zeros((yb, xb), dtype=np.float32)
            self._delta_bins_sig = sig
        return True

    def hit_test_domain(self, px: float, py: float) -> Optional[Tuple[int, int]]:
        info = self._domain_and_bins()
        if info is None:
            return None
        x0, x1, y0, y1, xb, yb = info
        if not (px >= x0 and px < x1 and py >= y0 and py < y1):
            return None
        dx = (x1 - x0) / float(xb)
        dy = (y1 - y0) / float(yb)
        u = (px - x0) / dx - 0.5
        v = (py - y0) / dy - 0.5
        ix = int(round(u))
        iy = int(round(v))
        ix = int(np.clip(ix, 0, xb - 1))
        iy = int(np.clip(iy, 0, yb - 1))
        return ix, iy

    def _resample_delta_to_input_locked(
        self,
    ) -> Optional[np.ndarray]:
        if self._last_input is None:
            return None

        info = self._domain_and_bins()
        if info is None:
            return None
        x0, x1, y0, y1, xb, yb = info
        if self._delta_alpha is None:
            return None

        img = self._last_input
        in_x0, in_x1 = float(img.x_range[0]), float(img.x_range[1])
        in_y0, in_y1 = float(img.y_range[0]), float(img.y_range[1])
        in_vals = img.values.astype(np.float32, copy=False) / 255.0
        in_ny, in_nx = int(in_vals.shape[0]), int(in_vals.shape[1])
        out_delta = np.zeros((in_ny, in_nx), dtype=np.float32)

        if in_nx < 1 or in_ny < 1 or in_x1 <= in_x0 or in_y1 <= in_y0:
            return out_delta

        in_dx = (in_x1 - in_x0) / float(in_nx)
        in_dy = (in_y1 - in_y0) / float(in_ny)
        px = in_x0 + (np.arange(in_nx, dtype=np.float64) + 0.5) * in_dx
        py = in_y0 + (np.arange(in_ny, dtype=np.float64) + 0.5) * in_dy
        PX, PY = np.meshgrid(px, py)
        fx = (PX - x0) / (x1 - x0) * float(xb)
        fy = (PY - y0) / (y1 - y0) * float(yb)
        ix = np.floor(fx).astype(np.int32)
        iy = np.floor(fy).astype(np.int32)
        inside = (PX >= x0) & (PX < x1) & (PY >= y0) & (PY < y1)
        if np.any(inside):
            ixc = np.clip(ix[inside], 0, xb - 1)
            iyc = np.clip(iy[inside], 0, yb - 1)
            out_delta[inside] = self._delta_alpha[iyc, ixc]
        return out_delta

    def _emit_output_from_last_input_locked(self) -> None:
        if self._last_input is None or self._delta_alpha is None:
            return
        img = self._last_input
        alpha_in = img.values.astype(np.float32, copy=False) / 255.0
        delta_in = self._resample_delta_to_input_locked()
        if delta_in is None:
            return
        alpha_out = _clamp_f32(alpha_in + delta_in, 0.0, 1.0)
        vals_u8 = (alpha_out * 255.0).round().astype(np.uint8)
        out_rgb = img.rgb.astype(np.uint8, copy=False) if img.rgb is not None else None
        self.send_data(
            "image",
            BoundGrayscaleImage(
                (float(img.x_range[0]), float(img.x_range[1])),
                (float(img.y_range[0]), float(img.y_range[1])),
                vals_u8,
                rgb=out_rgb,
            ),
        )

    def emit_brush_if_possible(self) -> None:
        """Для UI: пересчитать output на основании delta буфера и последнего input."""
        with self._lock:
            if not self._ensure_delta_bins_locked():
                return
            if self._last_input is None:
                return
            self._emit_output_from_last_input_locked()

    def paint_at_domain(
        self,
        px: float,
        py: float,
        sign: float,
    ) -> Optional[Tuple[int, int]]:
        """
        px/py — мировые координаты.
        sign — +1 увеличивает delta, -1 уменьшает delta.
        Возвращает ближайший (ix,iy) cell или None если вне домена.
        """
        # Важно: здесь только запись в delta_alpha.
        # Пересчёт output делается в process() при приходе нового входного кадра.
        if not self._ensure_delta_bins_locked():
            return None
        hit = self.hit_test_domain(px, py)
        if hit is None:
            return None
        ix0, iy0 = hit

        radius = int(self.get_param("brush_radius_px", 2))
        radius = int(max(1, radius))
        strength = float(self.get_param("brush_strength", 0.25))
        strength = float(np.clip(strength, 0.0, 10.0))
        falloff_mode = str(self.get_param("falloff_mode", "linear"))

        if numba is not None:
            falloff_mode_int = 1 if falloff_mode == "smooth" else 0
            _numba_apply_brush_delta_alpha(
                self._delta_alpha,
                int(ix0),
                int(iy0),
                int(radius),
                float(sign),
                float(strength),
                int(falloff_mode_int),
            )
        else:
            # Падение назад на python-циклы.
            r2 = float(radius * radius)
            for jy in range(
                max(0, iy0 - radius),
                min(self._delta_alpha.shape[0] - 1, iy0 + radius) + 1,
            ):
                dy = float(jy - iy0)
                for jx in range(
                    max(0, ix0 - radius),
                    min(self._delta_alpha.shape[1] - 1, ix0 + radius) + 1,
                ):
                    dx = float(jx - ix0)
                    d2 = dx * dx + dy * dy
                    if d2 > r2:
                        continue
                    d = float(np.sqrt(d2))
                    t = d / float(radius)
                    if falloff_mode == "smooth":
                        w = max(0.0, 1.0 - t) ** 2
                    else:
                        w = max(0.0, 1.0 - t)
                    delta = float(self._delta_alpha[jy, jx])
                    delta = float(
                        np.clip(delta + float(sign) * strength * w, -1.0, 1.0)
                    )
                    self._delta_alpha[jy, jx] = delta

        return hit

    def process(self) -> None:
        """
        При приходе входного изображения:
        - пересемплируем delta буфер на сетку входа
        - alpha_out = clip(alpha_in + delta_resampled, 0..1)
        - отправим выходной BoundGrayscaleImage
        """
        last: Optional[BoundGrayscaleImage] = None
        n_items = 0
        while self.has_data("image"):
            raw = self.get_data("image")
            n_items += 1
            if isinstance(raw, BoundGrayscaleImage):
                last = raw

        if last is None:
            self.processed_count += n_items
            return

        with self._lock:
            if not self._ensure_delta_bins_locked():
                self.processed_count += n_items
                return
            self._last_input = last
            self._emit_output_from_last_input_locked()

        self.processed_count += n_items

    # ---- persistence for graph.json ----
    def get_save_payload(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._delta_alpha is None:
                return None
            delta = self._delta_alpha
            # Store in int8 (for compact JSON) as in older graph4.json.
            scale = float(self._DELTA_SCALE)
            di8 = np.clip(np.round(delta * scale), -127, 127).astype(np.int8)
            b = di8.tobytes()
            gz = gzip.compress(b, compresslevel=3)
            b64 = base64.b64encode(gz).decode("ascii")
            yb, xb = di8.shape[0], di8.shape[1]
            return {
                "delta_alpha_i8_gz_b64": b64,
                "delta_scale": scale,
                "shape": [int(yb), int(xb)],
            }

    def load_save_payload(self, payload: dict) -> None:
        if not isinstance(payload, dict):
            return
        info = self._domain_and_bins()
        if info is None:
            return
        _x0, _x1, _y0, _y1, xb, yb = info

        b64 = payload.get("delta_alpha_i8_gz_b64")
        if b64 is None:
            return
        scale = float(payload.get("delta_scale", self._DELTA_SCALE))
        stored_shape = payload.get("shape") or [yb, xb]
        if not isinstance(stored_shape, (list, tuple)) or len(stored_shape) != 2:
            stored_shape = [yb, xb]

        try:
            gz_bytes = base64.b64decode(str(b64))
            raw = gzip.decompress(gz_bytes)
            arr = np.frombuffer(raw, dtype=np.int8)
        except Exception:
            return

        sy = int(stored_shape[0])
        sx = int(stored_shape[1])
        if sy <= 0 or sx <= 0:
            return
        if arr.size != sy * sx:
            # Backward compat: if shape doesn't match, just try a safe reshape.
            # (We don't guess beyond matching size.)
            guess = min(sy, yb) * min(sx, xb)
            if guess <= 0:
                return
            arr = arr[:guess]
            sy, sx = min(sy, yb), min(sx, xb)

        try:
            di8 = arr.reshape((sy, sx))
        except Exception:
            return

        delta = np.zeros((yb, xb), dtype=np.float32)
        hy = min(int(di8.shape[0]), yb)
        wx = min(int(di8.shape[1]), xb)
        if hy > 0 and wx > 0:
            delta[:hy, :wx] = di8[:hy, :wx].astype(np.float32) / max(scale, 1e-9)
            delta = _clamp_f32(delta, -1.0, 1.0)

        with self._lock:
            self._delta_alpha = delta
            self._delta_bins_sig = (xb, yb)

