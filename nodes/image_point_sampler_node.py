# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image

from i18n import tr
from .bound_image import BoundGrayscaleImage
from .node import Node
from .point_format import POINT_DIM_WITH_RGB


class ImagePointSamplerNode(Node):
    """
    Генерирует батч точек по изображению:
      - x, y: в x_range/y_range, сопоставлены с сеткой изображения; при наличии альфы
        распределение позиций пропорционально альфе (values у BoundGrayscaleImage — альфа).
      - RGB: из выбранных пикселей.
    Отправка по trigger.
    Вход «image»: BoundGrayscaleImage — values = вес/альфа для сэмплинга, rgb — цвет.
    Файл: RGBA даёт альфу; строки по Y переворачиваются под конвенцию «y вверх» как у BoundGrayscaleImage.
    """

    graph_label_i18n_key = "node_graph_image_point_sampler"

    def __init__(self, queue_size: int = 1000, name: Optional[str] = None) -> None:
        super().__init__(
            input_ports=["image", "trigger"],
            output_ports=["output"],
            queue_size=queue_size,
            name=name,
        )
        self.set_param("path", "")
        self.set_param("prefer_file_over_input", False)
        self.set_param("batch_size", 256)
        self.set_param("k", 5)
        self.set_param("x_range", (-1.0, 1.0))
        self.set_param("y_range", (-1.0, 1.0))
        self._img_rgb: Optional[np.ndarray] = None
        self._img_density: Optional[np.ndarray] = None  # H,W float, веса пикселей (альфа)
        self._img_cache_key: Optional[Tuple[str, int, int]] = None
        self._port_rgb: Optional[np.ndarray] = None
        self._port_density: Optional[np.ndarray] = None

    def get_editor_hint(self) -> Optional[str]:
        return tr("node_img_sampler_hint")

    def get_param_display_name(self, name: str) -> Optional[str]:
        names = {
            "path": tr("node_img_sampler_param_path"),
            "prefer_file_over_input": tr("node_img_sampler_param_prefer_file"),
            "batch_size": tr("node_img_sampler_param_batch_size"),
            "k": tr("node_img_sampler_param_k"),
            "x_range": tr("node_img_sampler_param_x_range"),
            "y_range": tr("node_img_sampler_param_y_range"),
        }
        return names.get(name)

    def get_param_row_widget(self, name: str) -> Optional[str]:
        if name == "path":
            return "file_path"
        if name == "batch_size":
            return "slider"
        return None

    def get_param_slider_range(self, name: str) -> Optional[Tuple[float, float]]:
        if name == "batch_size":
            return (1.0, 1_000_000.0)
        return None

    @staticmethod
    def _bound_to_port_bundle(b: BoundGrayscaleImage) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """RGB (H,W,3) uint8 и плотность (H,W) float из values (альфа/вес)."""
        v = np.asarray(b.values, dtype=np.uint8)
        if v.ndim != 2 or v.size < 1:
            return None
        h, w = int(v.shape[0]), int(v.shape[1])
        density = np.maximum(v.astype(np.float64), 0.0)
        if b.rgb is not None:
            r = np.asarray(b.rgb, dtype=np.uint8)
            if r.ndim != 3 or r.shape[2] != 3 or r.shape[0] != h or r.shape[1] != w:
                return None
            rgb = np.ascontiguousarray(r)
        else:
            rgb = np.stack([v, v, v], axis=-1)
        return rgb, density

    def _sampling_bundle(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """(rgb uint8 HxWx3, density float HxW)."""
        if not bool(self.get_param("prefer_file_over_input", False)):
            if self._port_rgb is not None and self._port_density is not None:
                return self._port_rgb, self._port_density
        return self._load_file_bundle()

    def _load_file_bundle(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        path_s = str(self.get_param("path", "")).strip()
        if not path_s:
            self._img_rgb = None
            self._img_density = None
            self._img_cache_key = None
            return None
        p = Path(path_s).expanduser()
        try:
            st = p.stat()
        except OSError:
            self._img_rgb = None
            self._img_density = None
            self._img_cache_key = None
            return None

        key = (str(p.resolve()), int(st.st_mtime_ns), int(st.st_size))
        if self._img_rgb is not None and self._img_density is not None and self._img_cache_key == key:
            return self._img_rgb, self._img_density

        try:
            with Image.open(p) as im:
                rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        except Exception:
            self._img_rgb = None
            self._img_density = None
            self._img_cache_key = None
            return None

        if rgba.ndim != 3 or rgba.shape[2] != 4:
            self._img_rgb = None
            self._img_density = None
            self._img_cache_key = None
            return None
        # PIL: строка 0 — верх картинки. В BoundGrayscaleImage / мире: iy растёт снизу вверх
        # (y_range[0] внизу). Переворачиваем по Y, чтобы согласовать с входом image и гистограммой.
        rgb = np.ascontiguousarray(rgba[::-1, :, :3])
        density = np.maximum(rgba[::-1, :, 3].astype(np.float64), 0.0)
        self._img_rgb = rgb
        self._img_density = density
        self._img_cache_key = key
        return rgb, density

    @staticmethod
    def _sample_pixel_coords(
        h: int, w: int, density: np.ndarray, batch_size: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Возвращает iy, ix (int64 batch), и u,v в (0,1] — центрированный джиттер в ячейке
        для отображения в x_range/y_range.
        """
        n = h * w
        d = np.asarray(density, dtype=np.float64).ravel()
        s = float(d.sum())
        if s <= 0.0 or not np.isfinite(s):
            flat = np.random.randint(0, n, size=batch_size, dtype=np.int64)
        else:
            p = d / s
            flat = np.random.choice(n, size=batch_size, replace=True, p=p)
        iy = (flat // w).astype(np.int64)
        ix = (flat % w).astype(np.int64)
        ju = np.random.rand(batch_size).astype(np.float32)
        jv = np.random.rand(batch_size).astype(np.float32)
        u = (ix.astype(np.float32) + ju) / float(w)
        v = (iy.astype(np.float32) + jv) / float(h)
        return iy, ix, u, v

    def process(self) -> None:
        while self.has_data("image"):
            raw = self.get_data("image")
            if isinstance(raw, BoundGrayscaleImage):
                bnd = self._bound_to_port_bundle(raw)
                if bnd is not None:
                    self._port_rgb, self._port_density = bnd

        triggered = False
        while self.has_data("trigger"):
            _ = self.get_data("trigger")
            triggered = True
        if not triggered:
            return

        bundle = self._sampling_bundle()
        if bundle is None:
            return
        img, density = bundle

        h, w = int(img.shape[0]), int(img.shape[1])
        if h <= 0 or w <= 0:
            return
        if density.shape[0] != h or density.shape[1] != w:
            return

        batch_size = max(1, int(self.get_param("batch_size", 256)))
        k = max(2, int(self.get_param("k", 5)))
        out_dim = max(POINT_DIM_WITH_RGB, k)
        xr = self.get_param("x_range", (-1.0, 1.0))
        yr = self.get_param("y_range", (-1.0, 1.0))
        x0, x1 = float(xr[0]), float(xr[1])
        y0, y1 = float(yr[0]), float(yr[1])

        iy, ix, u_np, v_np = self._sample_pixel_coords(h, w, density, batch_size)

        batch = torch.zeros((batch_size, out_dim), dtype=torch.float32)
        batch[:, 0] = torch.from_numpy(u_np) * (x1 - x0) + x0
        batch[:, 1] = torch.from_numpy(v_np) * (y1 - y0) + y0

        rgb = img[iy, ix]
        batch[:, 2:5] = torch.from_numpy(rgb.astype(np.float32))
        if out_dim > 5:
            batch[:, 5:] = 0.0

        self.send_data("output", batch)
        self.processed_count += 1
