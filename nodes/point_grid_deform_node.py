# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

from __future__ import annotations

import threading
import base64
import gzip
from typing import Any, Optional, Tuple

import numpy as np
import torch

from i18n import tr
from .node import Node
from .tensor_compat import TORCH_AVAILABLE, is_point_batch, to_point_tensor


def _clamp01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


def _safe_clip_int(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(v)))


class PointGridDeformNode(Node):
    """
    Деформация точек по редактируемой сетке (grid warp).

    Идея:
    - на вход приходят points: torch.Tensor (n, k) float32, k >= 2; изменяем только x,y
    - узел хранит дискретизацию x_range/y_range + x_bins/y_bins и смещения delta_disp
      для узлов сетки (grid points).
    - кисть в превью редактирует delta_disp на узлах: узлы под кистью ищутся
      по позиции узла после текущей деформации; falloff — по world-расстоянию
      от этой позиции до центра кисти. Смещения добавляются в направлении движения
      кисти (in/out задаёт знак).
      затем узел преобразует сохранённые последние points и отправляет дальше.
    - точки вне x_range/y_range остаются без изменений.
    """

    def __init__(self, queue_size: int = 1000, name: Optional[str] = None) -> None:
        super().__init__(
            input_ports=["points"],
            output_ports=["output"],
            queue_size=queue_size,
            name=name,
        )

        # Домен сетки деформации (мир).
        self.set_param("x_range", (-1.0, 1.0))
        self.set_param("y_range", (-1.0, 1.0))
        # Число узлов сетки (не ячеек).
        self.set_param("x_bins", 10)
        self.set_param("y_bins", 10)

        # Параметры кисти: радиус задаётся в «шагах» сетки, переводится в world;
        # попадание и falloff — по расстоянию до уже деформированной позиции узла.
        self.set_param("brush_radius_px", 2)
        self.set_param("brush_strength", 0.25)  # доля от шага сетки (в world units)
        self.set_param("brush_type", "stroke")  # stroke | attract_repel

        self.set_param("falloff_mode", "linear")

        self._lock = threading.RLock()
        self._base_points: Optional[Any] = None
        self._base_points_sig: Optional[Tuple] = None

        # delta_disp: (y_bins, x_bins, 2) float32, world units.
        self._delta_disp: Optional[np.ndarray] = None
        self._grid_sig: Optional[Tuple[float, float, float, float, int, int]] = None

    def get_editor_hint(self) -> Optional[str]:
        return tr("node_warp_hint")

    def get_param_display_name(self, name: str) -> Optional[str]:
        names = {
            "x_range": tr("node_warp_param_x_range"),
            "y_range": tr("node_warp_param_y_range"),
            "x_bins": tr("node_warp_param_x_bins"),
            "y_bins": tr("node_warp_param_y_bins"),
            "brush_radius_px": tr("node_warp_param_brush_radius"),
            "brush_strength": tr("node_warp_param_brush_strength"),
            "brush_type": tr("node_warp_param_brush_type"),
            "falloff_mode": "falloff",
        }
        return names.get(name)

    def get_param_choices(self, name: str):
        if name == "brush_type":
            return [
                ("stroke", tr("node_warp_choice_stroke")),
                ("attract_repel", tr("node_warp_choice_attract_repel")),
            ]
        if name == "falloff_mode":
            return [("linear", "linear")]
        return None

    def get_domain_info(
        self,
    ) -> Optional[Tuple[float, float, float, float, int, int]]:
        xr = self.get_param("x_range", (-1.0, 1.0))
        yr = self.get_param("y_range", (-1.0, 1.0))
        x0, x1 = float(xr[0]), float(xr[1])
        y0, y1 = float(yr[0]), float(yr[1])
        xb = int(self.get_param("x_bins", 10))
        yb = int(self.get_param("y_bins", 10))
        if x1 <= x0 or y1 <= y0 or xb < 2 or yb < 2:
            return None
        return x0, x1, y0, y1, xb, yb

    def _grid_step_world(self) -> Optional[Tuple[float, float]]:
        info = self.get_domain_info()
        if info is None:
            return None
        x0, x1, y0, y1, xb, yb = info
        dx = (x1 - x0) / float(xb - 1)
        dy = (y1 - y0) / float(yb - 1)
        return dx, dy

    def _points_signature(self, pts: Any) -> Tuple:
        if TORCH_AVAILABLE and torch.is_tensor(pts):
            vals = pts.detach().cpu().contiguous()
            flat = vals.reshape(-1)
            n = int(flat.numel())
            if n <= 0:
                samples: Tuple[int, ...] = tuple()
            else:
                idxs = [
                    0,
                    n // 8,
                    n // 4,
                    (3 * n) // 8,
                    n // 2,
                    (5 * n) // 8,
                    (3 * n) // 4,
                    (7 * n) // 8,
                    n - 1,
                ]
                idxs = [int(_safe_clip_int(i, 0, n - 1)) for i in idxs]
                samples = tuple(int(flat[i].item()) for i in idxs)
            ptr = 0
            _us = getattr(vals, "untyped_storage", None)
            if _us is not None:
                stor = _us() if callable(_us) else _us
                if stor is not None and hasattr(stor, "data_ptr"):
                    ptr = int(stor.data_ptr())
            if ptr == 0:
                _sg = getattr(vals, "storage", None)
                if _sg is not None:
                    st = _sg() if callable(_sg) else _sg
                    if st is not None and hasattr(st, "data_ptr"):
                        ptr = int(st.data_ptr())
            sh = (int(vals.shape[0]), int(vals.shape[1]) if vals.ndim > 1 else 0)
            v00 = (
                float(vals[0, 0].item())
                if vals.ndim == 2 and vals.shape[0] > 0 and vals.shape[1] > 0
                else 0.0
            )
            return (ptr, sh, v00, samples)

        vals = np.asarray(pts)
        flat = vals.ravel()
        n = int(flat.size)
        if n <= 0:
            samples = tuple()
        else:
            idxs = [0, n // 8, n // 4, (3 * n) // 8, n // 2, (5 * n) // 8, (3 * n) // 4, (7 * n) // 8, n - 1]
            idxs = [int(_safe_clip_int(i, 0, n - 1)) for i in idxs]
            samples = tuple(int(flat[i]) for i in idxs)
        return (
            int(vals.__array_interface__["data"][0]),
            (int(vals.shape[0]), int(vals.shape[1]) if vals.ndim > 1 else 0),
            float(vals[0, 0]) if vals.ndim == 2 and vals.shape[0] > 0 and vals.shape[1] > 0 else 0.0,
            samples,
        )

    def _ensure_grid_locked(self) -> bool:
        info = self.get_domain_info()
        if info is None:
            return False
        x0, x1, y0, y1, xb, yb = info
        sig = (x0, x1, y0, y1, xb, yb)
        if self._grid_sig == sig and self._delta_disp is not None:
            return True
        # При изменении сетки сбрасываем дельту (простое поведение для UI).
        self._grid_sig = sig
        self._delta_disp = np.zeros((yb, xb, 2), dtype=np.float32)
        return True

    @staticmethod
    def _grid_control_xy(
        i: int,
        j: int,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        xb: int,
        yb: int,
    ) -> Tuple[float, float]:
        fi = float(i) / float(max(xb - 1, 1))
        fj = float(j) / float(max(yb - 1, 1))
        return x0 + fi * (x1 - x0), y0 + fj * (y1 - y0)

    def _grid_deformed_xy(
        self,
        i: int,
        j: int,
        delta_disp: np.ndarray,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        xb: int,
        yb: int,
    ) -> Tuple[float, float]:
        xc, yc = self._grid_control_xy(i, j, x0, x1, y0, y1, xb, yb)
        return (
            float(xc) + float(delta_disp[j, i, 0]),
            float(yc) + float(delta_disp[j, i, 1]),
        )

    def hit_test_domain(self, px: float, py: float) -> Optional[Tuple[int, int]]:
        """Ближайший узел сетки по позиции узла после текущей деформации (world), не по исходной сетке."""
        with self._lock:
            if not self._ensure_grid_locked():
                return None
            assert self._delta_disp is not None
            delta = self._delta_disp
            info = self.get_domain_info()
            if info is None:
                return None
            x0, x1, y0, y1, xb, yb = info
            steps = self._grid_step_world()
            if steps is None:
                return None
            dx_world, dy_world = steps
            step_world = float(min(dx_world, dy_world))
            radius_idx = int(self.get_param("brush_radius_px", 2))
            if radius_idx <= 0:
                radius_idx = 1
            radius_world = float(radius_idx) * step_world
            # Порог «попадания»: чуть шире радиуса кисти, чтобы UI не терял узел у края.
            hit_max = max(radius_world * 2.5, step_world * 2.0)

            best: Optional[Tuple[int, int]] = None
            best_d2 = float("inf")
            for j in range(yb):
                for i in range(xb):
                    xd, yd = self._grid_deformed_xy(
                        i, j, delta, x0, x1, y0, y1, xb, yb
                    )
                    ddx = float(px) - xd
                    ddy = float(py) - yd
                    d2 = ddx * ddx + ddy * ddy
                    if d2 < best_d2:
                        best_d2 = d2
                        best = (i, j)
            if best is None or best_d2 > hit_max * hit_max:
                return None
            return best

    def emit_warp_if_possible(self) -> None:
        """Пересчитать output, если есть base_points и grid установлена."""
        with self._lock:
            if self._base_points is None:
                return
            if not self._ensure_grid_locked():
                return
            assert self._delta_disp is not None
            out = self._warp_points(self._base_points, self._delta_disp)
            if TORCH_AVAILABLE and torch.is_tensor(out):
                self.send_data("output", out.contiguous())
            else:
                self.send_data("output", out)

    def _warp_points_numpy(
        self, pts: np.ndarray, delta_disp: np.ndarray
    ) -> np.ndarray:
        info = self.get_domain_info()
        if info is None:
            return pts
        x0, x1, y0, y1, xb, yb = info

        pts_out = pts.copy()
        xy = pts_out[:, :2].astype(np.float64, copy=False)
        x = xy[:, 0]
        y = xy[:, 1]

        inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
        if not np.any(inside):
            return pts_out

        u = (x[inside] - x0) / (x1 - x0) * float(xb - 1)
        v = (y[inside] - y0) / (y1 - y0) * float(yb - 1)

        i0 = np.floor(u).astype(np.int32)
        j0 = np.floor(v).astype(np.int32)
        i0 = np.clip(i0, 0, xb - 1)
        j0 = np.clip(j0, 0, yb - 1)
        i1 = np.clip(i0 + 1, 0, xb - 1)
        j1 = np.clip(j0 + 1, 0, yb - 1)

        tx = (u - i0.astype(np.float64)).astype(np.float64)
        ty = (v - j0.astype(np.float64)).astype(np.float64)

        d00 = delta_disp[j0, i0]
        d10 = delta_disp[j0, i1]
        d01 = delta_disp[j1, i0]
        d11 = delta_disp[j1, i1]

        w00 = (1.0 - tx) * (1.0 - ty)
        w10 = tx * (1.0 - ty)
        w01 = (1.0 - tx) * ty
        w11 = tx * ty

        disp = (
            d00 * w00[:, None]
            + d10 * w10[:, None]
            + d01 * w01[:, None]
            + d11 * w11[:, None]
        ).astype(np.float64, copy=False)

        pts_out[inside, 0] = x[inside] + disp[:, 0]
        pts_out[inside, 1] = y[inside] + disp[:, 1]
        return pts_out

    def _warp_points_torch(
        self, pt: torch.Tensor, delta_disp: np.ndarray
    ) -> torch.Tensor:
        info = self.get_domain_info()
        if info is None:
            return pt
        x0, x1, y0, y1, xb, yb = info

        pts_out = pt.clone()
        xy = pts_out[:, :2].to(dtype=torch.float64)
        x = xy[:, 0]
        y = xy[:, 1]

        inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
        if not bool(inside.any().item()):
            return pts_out

        u = (x[inside] - x0) / (x1 - x0) * float(xb - 1)
        v = (y[inside] - y0) / (y1 - y0) * float(yb - 1)

        i0 = torch.floor(u).long().clamp(0, xb - 1)
        j0 = torch.floor(v).long().clamp(0, yb - 1)
        i1 = (i0 + 1).clamp(0, xb - 1)
        j1 = (j0 + 1).clamp(0, yb - 1)

        tx = (u - i0.to(dtype=torch.float64)).to(torch.float64)
        ty = (v - j0.to(dtype=torch.float64)).to(torch.float64)

        ddt = torch.as_tensor(delta_disp, dtype=torch.float64, device=pt.device)
        d00 = ddt[j0, i0]
        d10 = ddt[j0, i1]
        d01 = ddt[j1, i0]
        d11 = ddt[j1, i1]

        w00 = (1.0 - tx) * (1.0 - ty)
        w10 = tx * (1.0 - ty)
        w01 = (1.0 - tx) * ty
        w11 = tx * ty

        disp = (
            d00 * w00.unsqueeze(1)
            + d10 * w10.unsqueeze(1)
            + d01 * w01.unsqueeze(1)
            + d11 * w11.unsqueeze(1)
        )

        x_in = x[inside]
        y_in = y[inside]
        pts_out[inside, 0] = (x_in + disp[:, 0]).to(dtype=pts_out.dtype)
        pts_out[inside, 1] = (y_in + disp[:, 1]).to(dtype=pts_out.dtype)
        return pts_out

    def _warp_points(self, pts: Any, delta_disp: np.ndarray) -> Any:
        if TORCH_AVAILABLE and is_point_batch(pts):
            return self._warp_points_torch(to_point_tensor(pts), delta_disp)
        return self._warp_points_numpy(np.asarray(pts), delta_disp)

    def process(self) -> None:
        # Берём последний батч points; для интерактива кисть будет пересчитывать output сама.
        last_pts: Optional[Any] = None
        while self.has_data("points"):
            raw = self.get_data("points")
            if not is_point_batch(raw):
                self.processed_count += 1
                continue
            last_pts = raw
            self.processed_count += 1

        if last_pts is None:
            return

        with self._lock:
            if not self._ensure_grid_locked():
                return
            sig = self._points_signature(last_pts)
            if self._base_points_sig is None or sig != self._base_points_sig:
                if TORCH_AVAILABLE:
                    self._base_points = (
                        last_pts.clone()
                        if torch.is_tensor(last_pts)
                        else to_point_tensor(last_pts)
                    )
                else:
                    self._base_points = np.asarray(last_pts, dtype=np.float64).copy()
                self._base_points_sig = sig
            out = self._warp_points(self._base_points, self._delta_disp)  # type: ignore[arg-type]
            if TORCH_AVAILABLE and torch.is_tensor(out):
                self.send_data("output", out.contiguous())
            else:
                self.send_data("output", out)

    def paint_at_domain(
        self,
        px: float,
        py: float,
        sign: float,
        mvx: Optional[float] = None,
        mvy: Optional[float] = None,
    ) -> Optional[Tuple[int, int]]:
        """
        px/py — мировые координаты сетки деформации.
        sign: +1 тянет контрольные узлы от центра, -1 — к центру.
        """
        with self._lock:
            if not self._ensure_grid_locked():
                return None
            assert self._delta_disp is not None
            info = self.get_domain_info()
            if info is None:
                return None
            x0, x1, y0, y1, xb, yb = info

            radius_idx = int(self.get_param("brush_radius_px", 2))
            if radius_idx <= 0:
                radius_idx = 1
            strength = float(self.get_param("brush_strength", 0.25))
            strength = float(np.clip(strength, 0.0, 10.0))
            falloff_mode = str(self.get_param("falloff_mode", "linear"))
            brush_type = str(self.get_param("brush_type", "stroke")).strip().lower()
            if brush_type not in ("stroke", "attract_repel"):
                brush_type = "stroke"

            steps = self._grid_step_world()
            if steps is None:
                return None
            dx_world, dy_world = steps
            step_world = float(min(dx_world, dy_world))
            # Радиус кисти в world: как раньше «в узлах», но расстояние до узла считаем
            # по уже деформированной позиции узла, а не по индексу в исходной сетке.
            radius_world = float(radius_idx) * step_world
            if radius_world <= 0.0:
                radius_world = step_world
            move_world = strength * step_world

            # Если есть вектор движения кисти (в world-координатах) — применяем его
            # как направление/компоненты смещения к узлам сетки.
            use_move_vec = False
            mvx_c = 0.0
            mvy_c = 0.0
            if mvx is not None and mvy is not None:
                mvx_f = float(mvx)
                mvy_f = float(mvy)
                mv_len = float(np.hypot(mvx_f, mvy_f))
                if mv_len > 1e-9:
                    # Ограничиваем длину, чтобы мазок не "взрывал" сетку при рывках.
                    max_move = 2.0 * step_world * float(max(radius_idx, 1))
                    if max_move <= 0.0:
                        max_move = step_world
                    if max_move > 0.0:
                        s = min(1.0, max_move / mv_len)
                        mvx_f *= s
                        mvy_f *= s
                    use_move_vec = True
                    mvx_c = mvx_f
                    mvy_c = mvy_f

            nearest: Optional[Tuple[int, int]] = None
            nearest_d2 = float("inf")

            # Все узлы: попадание и falloff по расстоянию (world) от деформированной точки до центра кисти.
            for j in range(yb):
                for i in range(xb):
                    xd, yd = self._grid_deformed_xy(
                        i, j, self._delta_disp, x0, x1, y0, y1, xb, yb
                    )
                    dx_w = float(px) - xd
                    dy_w = float(py) - yd
                    dist = float(np.hypot(dx_w, dy_w))
                    if dist > radius_world:
                        continue
                    d2 = dist * dist
                    if d2 < nearest_d2:
                        nearest_d2 = d2
                        nearest = (i, j)
                    if falloff_mode == "linear":
                        w = max(0.0, 1.0 - dist / radius_world)
                    else:
                        w = max(0.0, 1.0 - dist / radius_world)

                    if brush_type == "attract_repel":
                        # Притяжение/отталкивание к курсору:
                        # sign < 0 -> к курсору, sign > 0 -> от курсора.
                        # Направление от деформированного узла к курсору.
                        vx = float(px) - xd
                        vy = float(py) - yd
                        vm = float(np.hypot(vx, vy))
                        if vm < 1e-12:
                            continue
                        nx = vx / vm
                        ny = vy / vm
                        self._delta_disp[j, i, 0] = (
                            self._delta_disp[j, i, 0]
                            + float(-sign) * move_world * nx * w
                        )
                        self._delta_disp[j, i, 1] = (
                            self._delta_disp[j, i, 1]
                            + float(-sign) * move_world * ny * w
                        )
                    elif use_move_vec:
                        # Текущий режим: смещение по вектору движения кисти.
                        self._delta_disp[j, i, 0] = (
                            self._delta_disp[j, i, 0] + float(sign) * strength * w * mvx_c
                        )
                        self._delta_disp[j, i, 1] = (
                            self._delta_disp[j, i, 1] + float(sign) * strength * w * mvy_c
                        )
                    else:
                        # Фоллбек старого поведения без movement vector.
                        vx = xd - float(px)
                        vy = yd - float(py)
                        vm = float(np.hypot(vx, vy))
                        if vm < 1e-12:
                            continue
                        nx = vx / vm
                        ny = vy / vm
                        self._delta_disp[j, i, 0] = (
                            self._delta_disp[j, i, 0]
                            + float(sign) * move_world * nx * w
                        )
                        self._delta_disp[j, i, 1] = (
                            self._delta_disp[j, i, 1]
                            + float(sign) * move_world * ny * w
                        )

            # После мазка пересчитать output на сохранённых points (если они есть).
            if self._base_points is not None:
                assert self._delta_disp is not None
                out = self._warp_points(self._base_points, self._delta_disp)
                if TORCH_AVAILABLE and torch.is_tensor(out):
                    self.send_data("output", out.contiguous())
                else:
                    self.send_data("output", out)

            return nearest

    # ---- persistence for graph.json ----
    def get_save_payload(self) -> Optional[dict]:
        """
        Сохраняем delta_disp буфер деформации сетки (world units) отдельно от params,
        чтобы UI не пытался рисовать огромные массивы.
        """
        with self._lock:
            info = self.get_domain_info()
            if info is None:
                return None
            _x0, _x1, _y0, _y1, xb, yb = info
            delta = self._delta_disp
            if delta is None or delta.shape != (yb, xb, 2):
                delta = np.zeros((yb, xb, 2), dtype=np.float32)
            # Store float32 without quantization: gzip+base64 for compact JSON.
            b = delta.astype(np.float32, copy=False).tobytes()
            gz = gzip.compress(b, compresslevel=3)
            b64 = base64.b64encode(gz).decode("ascii")
            return {
                "delta_disp_f32_gz_b64": b64,
                "shape": [yb, xb, 2],
            }

    def load_save_payload(self, payload: dict) -> None:
        """Восстанавливаем delta_disp буфер деформации."""
        if not isinstance(payload, dict):
            return
        info = self.get_domain_info()
        if info is None:
            return
        x0, x1, y0, y1, xb, yb = info
        # Backward compatible:
        arr = payload.get("delta_disp")
        d: Optional[np.ndarray] = None
        if arr is not None:
            try:
                d = np.asarray(arr, dtype=np.float32)
            except Exception:
                d = None
        if d is None:
            b64 = payload.get("delta_disp_f32_gz_b64")
            if b64 is None:
                return
            try:
                gz_bytes = base64.b64decode(str(b64))
                raw = gzip.decompress(gz_bytes)
            except Exception:
                return
            stored_shape = payload.get("shape") or [yb, xb, 2]
            if not isinstance(stored_shape, (list, tuple)) or len(stored_shape) != 3:
                stored_shape = [yb, xb, 2]
            try:
                d = np.frombuffer(raw, dtype=np.float32).reshape(
                    (int(stored_shape[0]), int(stored_shape[1]), int(stored_shape[2]))
                )
            except Exception:
                return

        if d is None or d.ndim != 3 or d.shape[2] != 2:
            return
        out = np.zeros((yb, xb, 2), dtype=np.float32)
        h = min(int(d.shape[0]), yb)
        w = min(int(d.shape[1]), xb)
        if h > 0 and w > 0:
            out[:h, :w, :] = d[:h, :w, :].astype(np.float32)
        with self._lock:
            self._delta_disp = out
            self._grid_sig = (float(x0), float(x1), float(y0), float(y1), int(xb), int(yb))

