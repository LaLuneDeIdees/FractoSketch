# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

"""
Левая панель предпросмотра: мир с сохранением пропорций (ширина/высота = W/H панели в пикселях),
панорама (СКМ) и масштаб (колёсико) как в редакторе графа.
Слои: BoundGrayscaleImage из узлов ImageDisplayNode; values — альфа, при наличии rgb — цвет, иначе серый.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from nodes.bound_image import BoundGrayscaleImage
from nodes.torch_resampler import affine_nearest_sample_u8_to_float, resolve_resample_device, torch_available

# Слой: (изображение, аффинность кадра в мир: wx = a*px + b*py + tx, wy = c*px + d*py + ty).
PreviewLayer = Tuple[BoundGrayscaleImage, Tuple[float, float, float, float, float, float]]

ZOOM_STEP = 1.12
ZOOM_MIN_HALF_H = 1e-6
ZOOM_MAX_HALF_H = 1e6


def render_bound_grayscale_layers(
    img: np.ndarray,
    layers: Sequence[PreviewLayer],
    view_bounds: Tuple[float, float, float, float],
    background_rgb: Tuple[int, int, int] = (0, 0, 0),
) -> None:
    """
    Буфер img: numpy RGB (W, H, 3), индексация [x, y].
    view_bounds: (xmin, xmax, ymin, ymax), ось Y вверх; верх пикселя = ymax.
    """
    r0 = int(np.clip(int(background_rgb[0]), 0, 255))
    g0 = int(np.clip(int(background_rgb[1]), 0, 255))
    b0 = int(np.clip(int(background_rgb[2]), 0, 255))
    Wp, Hp = int(img.shape[0]), int(img.shape[1])
    xmin, xmax, ymin, ymax = view_bounds
    if xmax <= xmin or ymax <= ymin or Wp < 2 or Hp < 2:
        img[:, :, 0] = r0
        img[:, :, 1] = g0
        img[:, :, 2] = b0
        return

    img[:, :, 0] = r0
    img[:, :, 1] = g0
    img[:, :, 2] = b0

    if not layers:
        return

    device = resolve_resample_device()
    use_torch = torch_available() and device is not None
    if use_torch:
        import torch

        xmin, xmax, ymin, ymax = view_bounds
        wx = torch.linspace(float(xmin), float(xmax), Wp, dtype=torch.float32, device=device)
        wy = torch.linspace(float(ymax), float(ymin), Hp, dtype=torch.float32, device=device)
        WX = wx.unsqueeze(0).expand(Hp, Wp)
        WY = wy.unsqueeze(1).expand(Hp, Wp)

        composite = torch.stack(
            [
                torch.full((Hp, Wp), float(r0), dtype=torch.float32, device=device),
                torch.full((Hp, Wp), float(g0), dtype=torch.float32, device=device),
                torch.full((Hp, Wp), float(b0), dtype=torch.float32, device=device),
            ],
            dim=-1,
        )

        for layer, aff in layers:
            vals_u8 = layer.values
            if vals_u8.ndim != 2 or vals_u8.size == 0:
                continue
            ny, nx = int(vals_u8.shape[0]), int(vals_u8.shape[1])
            if nx < 1 or ny < 1:
                continue
            x0, x1 = float(layer.x_range[0]), float(layer.x_range[1])
            y0, y1 = float(layer.y_range[0]), float(layer.y_range[1])
            if x1 <= x0 or y1 <= y0:
                continue

            # rgb контракт: использовать layer.rgb только если shape совпадает.
            rgb_u8 = None
            if layer.rgb is not None and layer.rgb.shape[:2] == vals_u8.shape:
                rgb_u8 = layer.rgb

            out_rgb_01, ca_01 = affine_nearest_sample_u8_to_float(
                vals_u8,
                rgb_u8,
                (x0, x1),
                (y0, y1),
                aff,
                WX,
                WY,
                device=device,
            )

            # composite/фон работают в диапазоне 0..255.
            rgb_255 = out_rgb_01 * 255.0
            ca3 = ca_01.unsqueeze(-1)
            composite = composite * (1.0 - ca3) + rgb_255 * ca3

        out = composite.clamp(0.0, 255.0).to(torch.uint8).cpu().numpy()
        img[:, :, 0] = out[:, :, 0].T
        img[:, :, 1] = out[:, :, 1].T
        img[:, :, 2] = out[:, :, 2].T
        return

    wx = np.linspace(xmin, xmax, Wp, dtype=np.float32)
    wy = np.linspace(ymax, ymin, Hp, dtype=np.float32)
    WX = np.broadcast_to(wx, (Hp, Wp)).astype(np.float32, copy=False)
    WY = np.broadcast_to(wy[:, np.newaxis], (Hp, Wp)).astype(np.float32, copy=False)

    composite = np.stack(
        [
            np.full((Hp, Wp), np.float32(r0), dtype=np.float32),
            np.full((Hp, Wp), np.float32(g0), dtype=np.float32),
            np.full((Hp, Wp), np.float32(b0), dtype=np.float32),
        ],
        axis=-1,
    )

    for layer, aff in layers:
        vals_u8 = layer.values
        if vals_u8.ndim != 2 or vals_u8.size == 0:
            continue
        ny, nx = int(vals_u8.shape[0]), int(vals_u8.shape[1])
        if nx < 1 or ny < 1:
            continue
        x0, x1 = float(layer.x_range[0]), float(layer.x_range[1])
        y0, y1 = float(layer.y_range[0]), float(layer.y_range[1])
        if x1 <= x0 or y1 <= y0:
            continue

        a, b, c, d, tx, ty = (float(x) for x in aff)
        det = a * d - b * c
        if abs(det) < 1e-14:
            continue
        inv_a = d / det
        inv_b = -b / det
        inv_c = -c / det
        inv_d = a / det
        tx_f = np.float32(tx)
        ty_f = np.float32(ty)
        x0f = np.float32(x0)
        x1f = np.float32(x1)
        y0f = np.float32(y0)
        y1f = np.float32(y1)
        dwx = WX - tx_f
        dwy = WY - ty_f
        px = np.float32(inv_a) * dwx + np.float32(inv_b) * dwy
        py = np.float32(inv_c) * dwx + np.float32(inv_d) * dwy

        # Numpy fallback (torch отключён через FRACTALPAINTER_TORCH_RESAMPLE=0 или нет torch).
        inside = (px >= x0f) & (px < x1f) & (py >= y0f) & (py < y1f)
        if not np.any(inside):
            continue

        ix = np.floor((px - x0f) / (x1f - x0f) * np.float32(nx)).astype(np.int32)
        iy = np.floor((py - y0f) / (y1f - y0f) * np.float32(ny)).astype(np.int32)
        ix = np.clip(ix, 0, nx - 1)
        iy = np.clip(iy, 0, ny - 1)

        a = np.zeros((Hp, Wp), dtype=np.float32)
        v_in = vals_u8[iy[inside], ix[inside]].astype(np.float32)
        a[inside] = np.clip(
            v_in * np.float32(1.0 / 255.0), np.float32(0.0), np.float32(1.0)
        )

        rgb = np.zeros((Hp, Wp, 3), dtype=np.float32)
        if layer.rgb is not None and layer.rgb.shape[:2] == vals_u8.shape:
            rgb[inside] = layer.rgb[iy[inside], ix[inside], :].astype(np.float32)
        else:
            rgb[inside] = np.stack([v_in, v_in, v_in], axis=-1)

        one = np.float32(1.0)
        ca = a[:, :, np.newaxis]
        composite = composite * (one - ca) + rgb * ca

    out = np.clip(composite, 0, 255).astype(np.uint8)
    img[:, :, 0] = out[:, :, 0].T
    img[:, :, 1] = out[:, :, 1].T
    img[:, :, 2] = out[:, :, 2].T


def decode_ipc_preview_layers(items: List[Dict[str, Any]]) -> List[PreviewLayer]:
    """Восстановить слои предпросмотра из словарей, пришедших из дочернего процесса."""
    out: List[PreviewLayer] = []
    for item in items:
        vals = item.get("values")
        if vals is None:
            continue
        vals_u8 = np.asarray(vals, dtype=np.uint8)
        if vals_u8.ndim != 2 or vals_u8.size == 0:
            continue
        xr = item.get("x_range")
        yr = item.get("y_range")
        aff_t = item.get("aff")
        if xr is None or yr is None or aff_t is None or len(aff_t) != 6:
            continue
        x_range = (float(xr[0]), float(xr[1]))
        y_range = (float(yr[0]), float(yr[1]))
        rgb_u8 = item.get("rgb")
        if rgb_u8 is not None:
            rgb_u8 = np.asarray(rgb_u8, dtype=np.uint8)
        snap = BoundGrayscaleImage(x_range, y_range, vals_u8, rgb=rgb_u8)
        aff = tuple(float(x) for x in aff_t)
        out.append((snap, aff))
    return out


def collect_preview_layers(nodes: Iterable) -> List[PreviewLayer]:
    from nodes.image_display_node import ImageDisplayNode

    out: List[PreviewLayer] = []
    for n in nodes:
        if isinstance(n, ImageDisplayNode):
            latest = n.get_latest()
            if latest is not None:
                aff = (
                    float(n.get_param("a", 1.0)),
                    float(n.get_param("b", 0.0)),
                    float(n.get_param("c", 0.0)),
                    float(n.get_param("d", 1.0)),
                    float(n.get_param("tx", 0.0)),
                    float(n.get_param("ty", 0.0)),
                )
                out.append((latest, aff))
    return out


class FractalPreviewPanel:
    """
    Вид хранится как (x_min, x_max, y_min, y_max) в мировых координатах (Y вверх).
    Инвариант: (x_max - x_min) / (y_max - y_min) == view_w / view_h — равный масштаб по осям.
    По умолчанию центр (0,0), по вертикали [-1, 1], по горизонтали диапазон согласован с пропорциями панели.
    """

    def __init__(self, viewport: Tuple[int, int, int, int]) -> None:
        self.vp_x, self.vp_y, self.view_w, self.view_h = viewport
        self._panning = False
        self._pan_last: Tuple[float, float] | None = None
        self.reset_view()

    def set_viewport(self, viewport: Tuple[int, int, int, int]) -> None:
        """Обновить прямоугольник панели с сохранением центра и масштаба по Y."""
        vx, vy, vw, vh = viewport
        vw = int(max(1, vw))
        vh = int(max(1, vh))
        cx = 0.5 * (self.x_min + self.x_max)
        cy = 0.5 * (self.y_min + self.y_max)
        half_h = 0.5 * (self.y_max - self.y_min)
        self.vp_x, self.vp_y, self.view_w, self.view_h = int(vx), int(vy), vw, vh
        half_h = float(np.clip(half_h, ZOOM_MIN_HALF_H, ZOOM_MAX_HALF_H))
        half_w = half_h * self.aspect
        self.x_min = cx - half_w
        self.x_max = cx + half_w
        self.y_min = cy - half_h
        self.y_max = cy + half_h

    @property
    def aspect(self) -> float:
        return self.view_w / max(self.view_h, 1)

    def get_view_bounds(self) -> Tuple[float, float, float, float]:
        return (self.x_min, self.x_max, self.y_min, self.y_max)

    def reset_view(self) -> None:
        """Центр (0,0), по Y [-1, 1], по X диапазон согласован с aspect панели."""
        half_h = 1.0
        half_w = half_h * self.aspect
        self.x_min = -half_w
        self.x_max = half_w
        self.y_min = -half_h
        self.y_max = half_h
        self._enforce_zoom_limits()

    def _enforce_zoom_limits(self) -> None:
        cx = 0.5 * (self.x_min + self.x_max)
        cy = 0.5 * (self.y_min + self.y_max)
        half_h = 0.5 * (self.y_max - self.y_min)
        half_h = float(np.clip(half_h, ZOOM_MIN_HALF_H, ZOOM_MAX_HALF_H))
        half_w = half_h * self.aspect
        self.x_min = cx - half_w
        self.x_max = cx + half_w
        self.y_min = cy - half_h
        self.y_max = cy + half_h

    def global_to_local(self, sx: float, sy: float) -> Tuple[float, float]:
        return sx - self.vp_x, sy - self.vp_y

    def local_to_world(self, lx: float, ly: float) -> Tuple[float, float]:
        """Локальные координаты панели -> мировые (ось Y вверх)."""
        Wp, Hp = float(self.view_w), float(self.view_h)
        fr_x = (lx + 0.5) / Wp
        fr_y = (ly + 0.5) / Hp
        wx = self.x_min + fr_x * (self.x_max - self.x_min)
        wy = self.y_max - fr_y * (self.y_max - self.y_min)
        return wx, wy

    def world_to_local(self, wx: float, wy: float) -> Tuple[float, float]:
        """Мировые координаты -> локальные координаты панели."""
        W = self.x_max - self.x_min
        H = self.y_max - self.y_min
        if W <= 0 or H <= 0:
            return 0.0, 0.0
        fr_x = (wx - self.x_min) / W
        fr_y = (self.y_max - wy) / H
        lx = fr_x * self.view_w - 0.5
        ly = fr_y * self.view_h - 0.5
        return lx, ly

    def contains_screen(self, screen_pos: Tuple[int, int]) -> bool:
        sx, sy = screen_pos
        return (
            self.vp_x <= sx < self.vp_x + self.view_w
            and self.vp_y <= sy < self.vp_y + self.view_h
        )

    def pan_pixels(self, dx_px: float, dy_px: float) -> None:
        """Сдвиг вида в пикселях (как перетаскивание карты: вправо — мир влево)."""
        W = self.x_max - self.x_min
        H = self.y_max - self.y_min
        self.x_min -= dx_px / self.view_w * W
        self.x_max -= dx_px / self.view_w * W
        # Мир Y вверх, экран Y вниз — вертикаль со знаком, противоположным горизонтали.
        self.y_min += dy_px / self.view_h * H
        self.y_max += dy_px / self.view_h * H

    def zoom_at(self, mx: float, my: float, factor: float) -> None:
        """Масштабирование к точке (mx, my) в локальных координатах панели. factor > 1 — приближение."""
        Wp, Hp = float(self.view_w), float(self.view_h)
        W = self.x_max - self.x_min
        H = self.y_max - self.y_min
        if W <= 0 or H <= 0:
            return
        fr_x = (mx + 0.5) / Wp
        fr_y = (my + 0.5) / Hp
        wx0 = self.x_min + fr_x * W
        wy0 = self.y_max - fr_y * H
        Wn = W / factor
        Hn = H / factor
        half_h = 0.5 * Hn
        if half_h < ZOOM_MIN_HALF_H or half_h > ZOOM_MAX_HALF_H:
            return
        self.x_min = wx0 - fr_x * Wn
        self.x_max = self.x_min + Wn
        self.y_max = wy0 + fr_y * Hn
        self.y_min = self.y_max - Hn
        self._enforce_zoom_limits()

    def render(
        self,
        img: np.ndarray,
        engine_nodes: Iterable,
        *,
        background_rgb: Tuple[int, int, int] = (0, 0, 0),
    ) -> None:
        layers = collect_preview_layers(engine_nodes)
        render_bound_grayscale_layers(
            img, layers, self.get_view_bounds(), background_rgb=background_rgb
        )

    def render_layers(
        self,
        img: np.ndarray,
        layers: Sequence[PreviewLayer],
        background_rgb: Tuple[int, int, int] = (0, 0, 0),
    ) -> None:
        """Отрисовка уже собранных слоёв (например, из IPC дочернего движка)."""
        render_bound_grayscale_layers(
            img, layers, self.get_view_bounds(), background_rgb=background_rgb
        )
