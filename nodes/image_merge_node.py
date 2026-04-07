# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from i18n import tr
from .bound_image import BoundGrayscaleImage
from .node import Node

from .torch_resampler import affine_nearest_sample_u8_to_float, resolve_resample_device, torch_available


def _sample_image_domain(
    img: BoundGrayscaleImage,
    px: np.ndarray,
    py: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    px, py — координаты в x_range/y_range кадра (левая/нижняя граница как в BoundGrayscaleImage).
    Возвращает rgb float64 [0,1] формы (*px.shape, 3), alpha float64 [0,1].
    """
    px = np.asarray(px, dtype=np.float64)
    py = np.asarray(py, dtype=np.float64)
    x0, x1 = float(img.x_range[0]), float(img.x_range[1])
    y0, y1 = float(img.y_range[0]), float(img.y_range[1])
    vals = img.values
    ny, nx = int(vals.shape[0]), int(vals.shape[1])
    shape = px.shape
    flat_px = px.ravel()
    flat_py = py.ravel()
    n = flat_px.size
    rgb = np.zeros((n, 3), dtype=np.float64)
    a = np.zeros(n, dtype=np.float64)
    if nx < 1 or ny < 1 or x1 <= x0 or y1 <= y0:
        return rgb.reshape(*shape, 3), a.reshape(shape)

    inside = (flat_px >= x0) & (flat_px < x1) & (flat_py >= y0) & (flat_py < y1)
    if np.any(inside):
        ix = np.floor((flat_px[inside] - x0) / (x1 - x0) * nx).astype(np.int32)
        iy = np.floor((flat_py[inside] - y0) / (y1 - y0) * ny).astype(np.int32)
        ix = np.clip(ix, 0, nx - 1)
        iy = np.clip(iy, 0, ny - 1)
        v = vals[iy, ix].astype(np.float64) / 255.0
        a[inside] = v
        if img.rgb is not None:
            rgb[inside] = img.rgb[iy, ix].astype(np.float64) / 255.0
        else:
            rgb[inside, 0] = v
            rgb[inside, 1] = v
            rgb[inside, 2] = v

    return rgb.reshape(*shape, 3), a.reshape(shape)


def _sample_image_at_world_affine(
    img: BoundGrayscaleImage,
    WX: np.ndarray,
    WY: np.ndarray,
    a: float,
    b: float,
    c: float,
    d: float,
    tx: float,
    ty: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Как у ImageDisplay: (wx, wy) = (a*px + b*py + tx, c*px + d*py + ty), (px,py) в домене кадра.
    Здесь (WX, WY) — точки выходной сетки в мире; обратное отображение к (px, py) и сэмпл.
    """
    WX = np.asarray(WX, dtype=np.float64)
    WY = np.asarray(WY, dtype=np.float64)
    shape = WX.shape
    det = float(a * d - b * c)
    if abs(det) < 1e-14:
        z = np.zeros(shape, dtype=np.float64)
        return np.zeros((*shape, 3), dtype=np.float64), z

    inv_a = d / det
    inv_b = -b / det
    inv_c = -c / det
    inv_d = a / det
    flat_wx = WX.ravel()
    flat_wy = WY.ravel()
    dwx = flat_wx - tx
    dwy = flat_wy - ty
    px = inv_a * dwx + inv_b * dwy
    py = inv_c * dwx + inv_d * dwy
    return _sample_image_domain(img, px.reshape(shape), py.reshape(shape))


def _alpha_over(
    rgb_a: np.ndarray,
    a_a: np.ndarray,
    rgb_b: np.ndarray,
    a_b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Композит b над a (b — верхний слой). Porter–Duff source-over: b src, a dest."""
    aa = np.clip(a_a[..., None], 0.0, 1.0)
    ab = np.clip(a_b[..., None], 0.0, 1.0)
    ra = np.clip(rgb_a, 0.0, 1.0)
    rb = np.clip(rgb_b, 0.0, 1.0)
    out_a = ab[..., 0] + aa[..., 0] * (1.0 - ab[..., 0])
    premul = rb * ab + ra * aa * (1.0 - ab)
    eps = 1e-9
    out_rgb = np.divide(
        premul,
        np.maximum(out_a[..., None], eps),
        out=np.zeros_like(premul),
        where=(out_a[..., None] > eps),
    )
    return np.clip(out_rgb, 0.0, 1.0), np.clip(out_a, 0.0, 1.0)


def _merge_affine_tuple(params: dict, layer: int) -> Tuple[float, float, float, float, float, float]:
    i = int(layer)
    return (
        float(params.get(f"a{i}", 1.0)),
        float(params.get(f"b{i}", 0.0)),
        float(params.get(f"c{i}", 0.0)),
        float(params.get(f"d{i}", 1.0)),
        float(params.get(f"tx{i}", 0.0)),
        float(params.get(f"ty{i}", 0.0)),
    )


class ImageMergeNode(Node):
    """
    Два входа image_a, image_b (BoundGrayscaleImage): хранит последнее изображение с каждого входа.
    Сводит их в одно на сетке x_range × y_range с числом ячеек x_bins × y_bins (как у Hist).
    Перед сэмплом каждое изображение позиционируется аффинно в мире сетки (параметры a0..ty0 и a1..ty1),
    по тому же правилу, что ImageDisplay: (wx, wy) = (a*px + b*py + tx, c*px + d*py + ty).
    Смешивание по альфе: верхний слой — image_b (поверх image_a).
    """

    def __init__(self, queue_size: int = 1000, name: Optional[str] = None) -> None:
        super().__init__(
            input_ports=["image_a", "image_b"],
            output_ports=["image"],
            queue_size=queue_size,
            name=name,
        )
        self.params = {
            "x_range": (0.0, 1.0),
            "y_range": (0.0, 1.0),
            "x_bins": 10,
            "y_bins": 10,
        }
        for i in (0, 1):
            self.params[f"a{i}"] = 1.0
            self.params[f"b{i}"] = 0.0
            self.params[f"c{i}"] = 0.0
            self.params[f"d{i}"] = 1.0
            self.params[f"tx{i}"] = 0.0
            self.params[f"ty{i}"] = 0.0
        self._last_a: Optional[BoundGrayscaleImage] = None
        self._last_b: Optional[BoundGrayscaleImage] = None

    def get_editor_hint(self) -> Optional[str]:
        return tr("node_merge_hint")

    def get_param_display_name(self, name: str) -> Optional[str]:
        names = {
            "x_range": tr("node_merge_param_x_range"),
            "y_range": tr("node_merge_param_y_range"),
            "x_bins": tr("node_merge_param_x_bins"),
            "y_bins": tr("node_merge_param_y_bins"),
            "a0": tr("node_merge_param_a0"),
            "b0": tr("node_merge_param_b0"),
            "c0": tr("node_merge_param_c0"),
            "d0": tr("node_merge_param_d0"),
            "tx0": tr("node_merge_param_tx0"),
            "ty0": tr("node_merge_param_ty0"),
            "a1": tr("node_merge_param_a1"),
            "b1": tr("node_merge_param_b1"),
            "c1": tr("node_merge_param_c1"),
            "d1": tr("node_merge_param_d1"),
            "tx1": tr("node_merge_param_tx1"),
            "ty1": tr("node_merge_param_ty1"),
        }
        return names.get(name)

    def _merge_locked(self) -> Optional[BoundGrayscaleImage]:
        la = self._last_a
        lb = self._last_b
        if la is None and lb is None:
            return None
        xr = self.params["x_range"]
        yr = self.params["y_range"]
        xmin, xmax = float(xr[0]), float(xr[1])
        ymin, ymax = float(yr[0]), float(yr[1])
        x_bins = int(self.params.get("x_bins", 1))
        y_bins = int(self.params.get("y_bins", 1))
        if xmax <= xmin or ymax <= ymin or x_bins < 1 or y_bins < 1:
            return None

        aff0 = _merge_affine_tuple(self.params, 0)
        aff1 = _merge_affine_tuple(self.params, 1)

        dx = (xmax - xmin) / float(x_bins)
        dy = (ymax - ymin) / float(y_bins)
        px = xmin + (np.arange(x_bins, dtype=np.float64) + 0.5) * dx
        py = ymin + (np.arange(y_bins, dtype=np.float64) + 0.5) * dy
        PX, PY = np.meshgrid(px, py)

        device = resolve_resample_device()
        use_torch = torch_available() and device is not None

        if la is not None and lb is not None:
            if use_torch and torch_available():
                # torch: все вычисления в float32 + nearest sampling.
                import torch

                WX_t = torch.from_numpy(PX.astype(np.float32, copy=False)).to(device=device)
                WY_t = torch.from_numpy(PY.astype(np.float32, copy=False)).to(device=device)
                ra, aa = affine_nearest_sample_u8_to_float(
                    la.values,
                    la.rgb,
                    la.x_range,
                    la.y_range,
                    aff0,
                    WX_t,
                    WY_t,
                    device=device,
                )
                rb, ab = affine_nearest_sample_u8_to_float(
                    lb.values,
                    lb.rgb,
                    lb.x_range,
                    lb.y_range,
                    aff1,
                    WX_t,
                    WY_t,
                    device=device,
                )

                aa = torch.clamp(aa, 0.0, 1.0)
                ab = torch.clamp(ab, 0.0, 1.0)
                out_a = ab + aa * (1.0 - ab)
                eps = 1e-9
                ab3 = ab[..., None]
                aa3 = aa[..., None]
                premul = rb * ab3 + ra * aa3 * (1.0 - ab3)
                out_rgb = torch.where(
                    out_a[..., None] > eps,
                    premul / torch.clamp(out_a[..., None], min=eps),
                    torch.zeros_like(premul),
                )
                vals_u8 = torch.clamp(torch.round(out_a * 255.0), 0, 255).to(torch.uint8)
                rgb_u8 = torch.clamp(torch.round(out_rgb * 255.0), 0, 255).to(torch.uint8)

                return BoundGrayscaleImage(
                    (xmin, xmax),
                    (ymin, ymax),
                    vals_u8.cpu().numpy(),
                    rgb=rgb_u8.cpu().numpy(),
                )
            else:
                ra, aa = _sample_image_at_world_affine(la, PX, PY, *aff0)
                rb, ab = _sample_image_at_world_affine(lb, PX, PY, *aff1)
                out_rgb, out_a = _alpha_over(ra, aa, rb, ab)
        elif la is not None:
            if use_torch and torch_available():
                import torch

                WX_t = torch.from_numpy(PX.astype(np.float32, copy=False)).to(device=device)
                WY_t = torch.from_numpy(PY.astype(np.float32, copy=False)).to(device=device)
                out_rgb, out_a = affine_nearest_sample_u8_to_float(
                    la.values,
                    la.rgb,
                    la.x_range,
                    la.y_range,
                    aff0,
                    WX_t,
                    WY_t,
                    device=device,
                )
                vals_u8 = torch.clamp(torch.round(out_a * 255.0), 0, 255).to(torch.uint8)
                rgb_u8 = torch.clamp(torch.round(out_rgb * 255.0), 0, 255).to(torch.uint8)
                return BoundGrayscaleImage(
                    (xmin, xmax),
                    (ymin, ymax),
                    vals_u8.cpu().numpy(),
                    rgb=rgb_u8.cpu().numpy(),
                )
            else:
                out_rgb, out_a = _sample_image_at_world_affine(la, PX, PY, *aff0)
        else:
            if use_torch and torch_available():
                import torch

                WX_t = torch.from_numpy(PX.astype(np.float32, copy=False)).to(device=device)
                WY_t = torch.from_numpy(PY.astype(np.float32, copy=False)).to(device=device)
                out_rgb, out_a = affine_nearest_sample_u8_to_float(
                    lb.values,
                    lb.rgb,
                    lb.x_range,
                    lb.y_range,
                    aff1,
                    WX_t,
                    WY_t,
                    device=device,
                )
                vals_u8 = torch.clamp(torch.round(out_a * 255.0), 0, 255).to(torch.uint8)
                rgb_u8 = torch.clamp(torch.round(out_rgb * 255.0), 0, 255).to(torch.uint8)
                return BoundGrayscaleImage(
                    (xmin, xmax),
                    (ymin, ymax),
                    vals_u8.cpu().numpy(),
                    rgb=rgb_u8.cpu().numpy(),
                )
            else:
                out_rgb, out_a = _sample_image_at_world_affine(lb, PX, PY, *aff1)

        vals_u8 = np.clip(np.round(out_a * 255.0), 0, 255).astype(np.uint8)
        rgb_u8 = np.clip(np.round(out_rgb * 255.0), 0, 255).astype(np.uint8)
        return BoundGrayscaleImage(
            (xmin, xmax),
            (ymin, ymax),
            vals_u8,
            rgb=rgb_u8,
        )

    def process(self) -> None:
        changed = False
        while self.has_data("image_a"):
            raw = self.get_data("image_a")
            if isinstance(raw, BoundGrayscaleImage):
                with self.param_lock:
                    self._last_a = raw
                changed = True
            self.processed_count += 1
        while self.has_data("image_b"):
            raw = self.get_data("image_b")
            if isinstance(raw, BoundGrayscaleImage):
                with self.param_lock:
                    self._last_b = raw
                changed = True
            self.processed_count += 1

        if not changed:
            return
        self.emit_merged_if_possible()

    def emit_merged_if_possible(self) -> None:
        """Пересчитать выход по сохранённым кадрам и параметрам (для UI-превью без нового входа)."""
        with self.param_lock:
            merged = self._merge_locked()
        if merged is not None:
            self.send_data("image", merged)
