# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
from PIL import Image

from i18n import tr
from .bound_image import BoundGrayscaleImage
from .node import Node


class ImageSaveNode(Node):
    """
    Сохранение входного BoundGrayscaleImage в файл по флагу save_once.
    """

    def __init__(self, queue_size: int = 1000, name: Optional[str] = None) -> None:
        super().__init__(
            input_ports=["image"],
            output_ports=[],
            queue_size=queue_size,
            name=name,
        )
        self.set_param("path", "")
        self.set_param("save_once", False)
        self.set_param("format", "auto")
        self.set_param("include_alpha", True)
        # Если включено, входной alpha (values) будет скомпозитирован на одноцветный фон
        # вместо сохранения прозрачности (RGBA).
        self.set_param("flatten_alpha", False)
        self.set_param("background_rgb", (0, 0, 0))
        self.set_param("jpeg_quality", 95)
        self.set_param("png_compress_level", 6)

    def get_editor_hint(self) -> Optional[str]:
        return tr("node_img_save_hint")

    def get_param_display_name(self, name: str) -> Optional[str]:
        names = {
            "path": tr("node_img_save_param_path"),
            "save_once": tr("node_img_save_param_save_once"),
            "format": tr("node_img_save_param_format"),
            "include_alpha": tr("node_img_save_param_include_alpha"),
            "flatten_alpha": tr("node_img_save_param_flatten_alpha"),
            "background_rgb": tr("node_img_save_param_background_rgb"),
            "jpeg_quality": tr("node_img_save_param_jpeg_quality"),
            "png_compress_level": tr("node_img_save_param_png_compress"),
        }
        return names.get(name)

    def get_param_row_widget(self, name: str) -> Optional[str]:
        if name == "path":
            return "file_path"
        if name in ("jpeg_quality", "png_compress_level"):
            return "slider"
        if name == "background_rgb":
            return "rgb"
        return None

    def get_param_choices(self, name: str):
        if name == "format":
            return [
                ("auto", tr("node_img_save_choice_auto")),
                ("png", "png"),
                ("jpg", "jpg"),
                ("bmp", "bmp"),
                ("tiff", "tiff"),
                ("webp", "webp"),
            ]
        return None

    def get_param_slider_range(self, name: str) -> Optional[Tuple[float, float]]:
        if name == "jpeg_quality":
            return (1.0, 100.0)
        if name == "png_compress_level":
            return (0.0, 9.0)
        return None

    def set_param(self, name: str, value: Any) -> None:
        if name == "save_once":
            value = bool(value)
        elif name == "path":
            value = str(value) if value is not None else ""
        elif name == "format":
            value = str(value).lower()
            allowed = {"auto", "png", "jpg", "bmp", "tiff", "webp"}
            if value not in allowed:
                value = "auto"
        elif name == "include_alpha":
            value = bool(value)
        elif name == "flatten_alpha":
            value = bool(value)
        elif name == "background_rgb":
            # Поддерживаем list/tuple; храним как tuple[int,int,int] с клипом 0..255.
            try:
                if isinstance(value, (tuple, list)) and len(value) >= 3:
                    r = int(np.clip(int(value[0]), 0, 255))
                    g = int(np.clip(int(value[1]), 0, 255))
                    b = int(np.clip(int(value[2]), 0, 255))
                    value = (r, g, b)
                else:
                    value = (0, 0, 0)
            except Exception:
                value = (0, 0, 0)
        elif name == "jpeg_quality":
            try:
                value = int(round(float(value)))
            except Exception:
                value = 95
            value = int(np.clip(value, 1, 100))
        elif name == "png_compress_level":
            try:
                value = int(round(float(value)))
            except Exception:
                value = 6
            value = int(np.clip(value, 0, 9))
        super().set_param(name, value)

    def _resolve_format(self, path: str, fmt: str) -> str:
        if fmt != "auto":
            return fmt
        ext = Path(path).suffix.lower().lstrip(".")
        if ext in ("jpg", "jpeg"):
            return "jpg"
        if ext in ("png", "bmp", "tiff", "webp"):
            return ext
        return "png"

    def _to_pil(
        self,
        img: BoundGrayscaleImage,
        fmt: str,
        include_alpha: bool,
        *,
        flatten_alpha: bool,
        background_rgb: Tuple[int, int, int],
    ) -> Image.Image:
        # Сохраняем с отражением по Y (верх-низ).
        alpha_u8 = np.flipud(np.asarray(img.values, dtype=np.uint8))
        if img.rgb is None:
            if fmt == "jpg":
                return Image.fromarray(alpha_u8, mode="L").convert("RGB")
            return Image.fromarray(alpha_u8, mode="L")

        rgb_u8 = np.flipud(np.asarray(img.rgb, dtype=np.uint8))
        if flatten_alpha:
            a = alpha_u8.astype(np.float32) / 255.0
            bg = np.asarray(background_rgb, dtype=np.float32).reshape(1, 1, 3)
            rgb = rgb_u8.astype(np.float32)
            out = rgb * a[:, :, np.newaxis] + bg * (1.0 - a[:, :, np.newaxis])
            out_u8 = np.clip(out, 0, 255).astype(np.uint8)
            return Image.fromarray(out_u8, mode="RGB")

        if include_alpha and fmt != "jpg":
            rgba = np.dstack([rgb_u8, alpha_u8])
            return Image.fromarray(rgba, mode="RGBA")
        return Image.fromarray(rgb_u8, mode="RGB")

    def _save_image(self, img: BoundGrayscaleImage) -> None:
        path = str(self.get_param("path", "")).strip()
        if not path:
            return
        fmt = self._resolve_format(path, str(self.get_param("format", "auto")))
        include_alpha = bool(self.get_param("include_alpha", True))
        flatten_alpha = bool(self.get_param("flatten_alpha", False))
        background_rgb = self.get_param("background_rgb", (0, 0, 0))
        if not isinstance(background_rgb, (tuple, list)) or len(background_rgb) < 3:
            background_rgb = (0, 0, 0)
        background_rgb = (
            int(np.clip(int(background_rgb[0]), 0, 255)),
            int(np.clip(int(background_rgb[1]), 0, 255)),
            int(np.clip(int(background_rgb[2]), 0, 255)),
        )
        jpeg_quality = int(self.get_param("jpeg_quality", 95))
        png_compress = int(self.get_param("png_compress_level", 6))

        pil_img = self._to_pil(
            img,
            fmt,
            include_alpha,
            flatten_alpha=flatten_alpha,
            background_rgb=background_rgb,
        )
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        save_kwargs: dict[str, Any] = {}
        save_format: Optional[str] = None
        if fmt == "jpg":
            save_format = "JPEG"
            save_kwargs["quality"] = int(np.clip(jpeg_quality, 1, 100))
        elif fmt == "png":
            save_format = "PNG"
            save_kwargs["compress_level"] = int(np.clip(png_compress, 0, 9))
        elif fmt == "bmp":
            save_format = "BMP"
        elif fmt == "tiff":
            save_format = "TIFF"
        elif fmt == "webp":
            save_format = "WEBP"

        if save_format is not None:
            pil_img.save(path, format=save_format, **save_kwargs)
        else:
            pil_img.save(path, **save_kwargs)

    def process(self) -> None:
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

        if bool(self.get_param("save_once", False)):
            try:
                self._save_image(last)
            finally:
                self.set_param("save_once", False)
        self.processed_count += n_items
