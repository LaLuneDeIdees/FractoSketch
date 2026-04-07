# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np

from i18n import tr
from .bound_image import BoundGrayscaleImage
from .node import Node
from .torch_resampler import resolve_resample_device, torch_available

_PARAM_RANGES: Dict[str, Tuple[float, float]] = {
    "brightness": (-1.0, 1.0),
    "contrast": (0.25, 3.0),
    "saturation": (0.0, 2.0),
    "gamma": (0.2, 2.5),
    "sharpness": (0.0, 2.0),
    "soft_light": (0.0, 1.0),
}


def _box_blur_3ch(x: np.ndarray) -> np.ndarray:
    """x: (H, W, 3) float64; размытие 3×3, mode edge."""
    p = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
    return (
        p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
        + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
        + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    ) / 9.0


def _box_blur_1ch(x: np.ndarray) -> np.ndarray:
    """x: (H, W) float64; размытие 3×3, mode edge."""
    p = np.pad(x, ((1, 1), (1, 1)), mode="edge")
    return (
        p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
        + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
        + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    ) / 9.0


def _soft_light(b: np.ndarray, t: np.ndarray) -> np.ndarray:
    b = np.clip(b, 0.0, 1.0)
    t = np.clip(t, 0.0, 1.0)
    return np.where(
        t <= 0.5,
        2.0 * b * t + b * b * (1.0 - 2.0 * t),
        2.0 * b * (1.0 - t) + np.sqrt(np.maximum(b, 1e-12)) * (2.0 * t - 1.0),
    )


def _adjust_rgb(
    rgb: np.ndarray,
    brightness: float,
    contrast: float,
    saturation: float,
    gamma: float,
    sharpness: float,
    soft_light_mix: float,
) -> np.ndarray:
    x = np.clip(rgb.astype(np.float64), 0.0, 1.0)
    x = x + brightness * 0.5
    x = (x - 0.5) * contrast + 0.5
    g = float(np.clip(gamma, 0.05, 10.0))
    x = np.clip(x, 0.0, 1.0) ** (1.0 / g)
    l = (
        0.2989 * x[..., 0]
        + 0.5870 * x[..., 1]
        + 0.1140 * x[..., 2]
    )
    l3 = np.stack([l, l, l], axis=-1)
    x = l3 + saturation * (x - l3)
    x = np.clip(x, 0.0, 1.0)
    if sharpness > 1e-8:
        blur = _box_blur_3ch(x)
        x = x + sharpness * (x - blur)
        x = np.clip(x, 0.0, 1.0)
    if soft_light_mix > 1e-8:
        lum = (
            0.2989 * x[..., 0]
            + 0.5870 * x[..., 1]
            + 0.1140 * x[..., 2]
        )
        overlay = np.stack([lum, lum, lum], axis=-1)
        sl = _soft_light(x, overlay)
        x = (1.0 - soft_light_mix) * x + soft_light_mix * sl
        x = np.clip(x, 0.0, 1.0)
    return x


def _adjust_alpha(
    a: np.ndarray,
    brightness: float,
    contrast: float,
    gamma: float,
    sharpness: float,
    soft_light_mix: float,
) -> np.ndarray:
    """
    Обработка альфа-канала (values) так же, как визуально важных преобразований:
    яркость/контраст/гамма/резкость/soft light. Saturation к альфе не применяем.
    """
    x = np.clip(a.astype(np.float64), 0.0, 1.0)
    x = x + brightness * 0.5
    x = (x - 0.5) * contrast + 0.5
    g = float(np.clip(gamma, 0.05, 10.0))
    x = np.clip(x, 0.0, 1.0) ** (1.0 / g)
    if sharpness > 1e-8:
        blur = _box_blur_1ch(x)
        x = x + sharpness * (x - blur)
        x = np.clip(x, 0.0, 1.0)
    if soft_light_mix > 1e-8:
        sl = _soft_light(x, x)
        x = (1.0 - soft_light_mix) * x + soft_light_mix * sl
        x = np.clip(x, 0.0, 1.0)
    return x


def _process_image(img: BoundGrayscaleImage, params: Dict[str, float]) -> BoundGrayscaleImage:
    brightness = float(params.get("brightness", 0.0))
    contrast = float(params.get("contrast", 1.0))
    saturation = float(params.get("saturation", 1.0))
    gamma = float(params.get("gamma", 1.0))
    sharpness = float(params.get("sharpness", 0.0))
    soft_light_mix = float(params.get("soft_light", 0.0))

    # Torch на устройстве из resolve_resample_device() (CUDA или CPU).
    # FRACTALPAINTER_IMAGEPROCESS_CPU=1 — только numpy (без torch).
    force_numpy = os.getenv("FRACTALPAINTER_IMAGEPROCESS_CPU", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "cpu",
    )

    if not force_numpy:
        device = resolve_resample_device()
        if torch_available() and device is not None:
            import torch

            return _process_image_torch(
                img,
                device,
                brightness=brightness,
                contrast=contrast,
                saturation=saturation,
                gamma=gamma,
                sharpness=sharpness,
                soft_light_mix=soft_light_mix,
            )

    return _process_image_numpy(
        img,
        brightness=brightness,
        contrast=contrast,
        saturation=saturation,
        gamma=gamma,
        sharpness=sharpness,
        soft_light_mix=soft_light_mix,
    )


def _soft_light_np(b: np.ndarray, t: np.ndarray) -> np.ndarray:
    b = np.clip(b, 0.0, 1.0)
    t = np.clip(t, 0.0, 1.0)
    # В точности повторяем формулу из исходного кода, но на float32.
    return np.where(
        t <= 0.5,
        2.0 * b * t + b * b * (1.0 - 2.0 * t),
        2.0 * b * (1.0 - t) + np.sqrt(np.maximum(b, 1e-12)) * (2.0 * t - 1.0),
    )


def _process_image_numpy(
    img: BoundGrayscaleImage,
    brightness: float,
    contrast: float,
    saturation: float,
    gamma: float,
    sharpness: float,
    soft_light_mix: float,
) -> BoundGrayscaleImage:
    vals = img.values
    vals_f = vals.astype(np.float32) / 255.0

    # Alpha всегда считаем (она обязана учитываться для values).
    x_a = vals_f + brightness * 0.5
    x_a = (x_a - 0.5) * contrast + 0.5
    g = float(np.clip(gamma, 0.05, 10.0))
    x_a = np.clip(x_a, 0.0, 1.0) ** (1.0 / g)

    if sharpness > 1e-8:
        blur = _box_blur_1ch(x_a.astype(np.float64)).astype(np.float32)
        x_a = x_a + sharpness * (x_a - blur)
        x_a = np.clip(x_a, 0.0, 1.0)

    if soft_light_mix > 1e-8:
        sl = _soft_light_np(x_a, x_a)
        x_a = (1.0 - soft_light_mix) * x_a + soft_light_mix * sl
        x_a = np.clip(x_a, 0.0, 1.0)

    vals_u8 = (np.clip(x_a, 0.0, 1.0) * 255.0).round().astype(np.uint8)

    if img.rgb is None:
        return BoundGrayscaleImage(
            (float(img.x_range[0]), float(img.x_range[1])),
            (float(img.y_range[0]), float(img.y_range[1])),
            vals_u8,
            rgb=None,
        )

    rgb_f = img.rgb.astype(np.float32) / 255.0

    x = rgb_f + brightness * 0.5
    x = (x - 0.5) * contrast + 0.5
    x = np.clip(x, 0.0, 1.0) ** (1.0 / g)

    l = (
        0.2989 * x[..., 0]
        + 0.5870 * x[..., 1]
        + 0.1140 * x[..., 2]
    )
    l3 = np.stack([l, l, l], axis=-1)
    x = l3 + saturation * (x - l3)
    x = np.clip(x, 0.0, 1.0)

    if sharpness > 1e-8:
        blur = _box_blur_3ch(x.astype(np.float64)).astype(np.float32)
        x = x + sharpness * (x - blur)
        x = np.clip(x, 0.0, 1.0)

    if soft_light_mix > 1e-8:
        lum = (
            0.2989 * x[..., 0]
            + 0.5870 * x[..., 1]
            + 0.1140 * x[..., 2]
        )
        overlay = np.stack([lum, lum, lum], axis=-1)
        sl = _soft_light_np(x, overlay)
        x = (1.0 - soft_light_mix) * x + soft_light_mix * sl
        x = np.clip(x, 0.0, 1.0)

    rgb_u8 = (np.clip(x, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return BoundGrayscaleImage(
        (float(img.x_range[0]), float(img.x_range[1])),
        (float(img.y_range[0]), float(img.y_range[1])),
        vals_u8,
        rgb=rgb_u8,
    )


def _process_image_torch(
    img: BoundGrayscaleImage,
    device: "torch.device",
    brightness: float,
    contrast: float,
    saturation: float,
    gamma: float,
    sharpness: float,
    soft_light_mix: float,
) -> BoundGrayscaleImage:
    import torch
    import torch.nn.functional as F

    vals = torch.from_numpy(np.ascontiguousarray(img.values)).to(device=device, dtype=torch.float32)
    vals = vals.div(255.0)

    g = float(np.clip(gamma, 0.05, 10.0))
    inv_g = 1.0 / g

    # Alpha transform.
    x_a = vals + brightness * 0.5
    x_a = (x_a - 0.5) * contrast + 0.5
    x_a = torch.clamp(x_a, 0.0, 1.0).pow(inv_g)

    if sharpness > 1e-8:
        # box blur 3x3 with replicate padding:
        xa4 = x_a.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
        xa4 = F.pad(xa4, (1, 1, 1, 1), mode="replicate")
        blur = F.avg_pool2d(xa4, kernel_size=3, stride=1)
        blur = blur.squeeze(0).squeeze(0)
        x_a = x_a + sharpness * (x_a - blur)
        x_a = torch.clamp(x_a, 0.0, 1.0)

    if soft_light_mix > 1e-8:
        b = torch.clamp(x_a, 0.0, 1.0)
        t = b
        sl = torch.where(
            t <= 0.5,
            2.0 * b * t + b * b * (1.0 - 2.0 * t),
            2.0 * b * (1.0 - t) + torch.sqrt(torch.clamp(b, min=1e-12)) * (2.0 * t - 1.0),
        )
        x_a = (1.0 - soft_light_mix) * x_a + soft_light_mix * sl
        x_a = torch.clamp(x_a, 0.0, 1.0)

    vals_u8 = torch.clamp((x_a * 255.0).round(), 0, 255).to(torch.uint8).cpu().numpy()

    if img.rgb is None:
        return BoundGrayscaleImage(
            (float(img.x_range[0]), float(img.x_range[1])),
            (float(img.y_range[0]), float(img.y_range[1])),
            vals_u8,
            rgb=None,
        )

    rgb = torch.from_numpy(np.ascontiguousarray(img.rgb)).to(device=device, dtype=torch.float32)
    rgb = rgb.div(255.0)  # (H,W,3)
    x = rgb

    x = x + brightness * 0.5
    x = (x - 0.5) * contrast + 0.5
    x = torch.clamp(x, 0.0, 1.0).pow(inv_g)

    # Saturation around luminance.
    l = 0.2989 * x[..., 0] + 0.5870 * x[..., 1] + 0.1140 * x[..., 2]
    l3 = torch.stack([l, l, l], dim=-1)
    x = l3 + saturation * (x - l3)
    x = torch.clamp(x, 0.0, 1.0)

    if sharpness > 1e-8:
        x4 = x.permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)
        x4 = F.pad(x4, (1, 1, 1, 1), mode="replicate")
        blur = F.avg_pool2d(x4, kernel_size=3, stride=1)
        blur = blur.squeeze(0).permute(1, 2, 0)  # (H,W,3)
        x = x + sharpness * (x - blur)
        x = torch.clamp(x, 0.0, 1.0)

    if soft_light_mix > 1e-8:
        lum = 0.2989 * x[..., 0] + 0.5870 * x[..., 1] + 0.1140 * x[..., 2]
        overlay = torch.stack([lum, lum, lum], dim=-1)
        b = torch.clamp(x, 0.0, 1.0)
        t = torch.clamp(overlay, 0.0, 1.0)
        sl = torch.where(
            t <= 0.5,
            2.0 * b * t + b * b * (1.0 - 2.0 * t),
            2.0 * b * (1.0 - t) + torch.sqrt(torch.clamp(b, min=1e-12)) * (2.0 * t - 1.0),
        )
        x = (1.0 - soft_light_mix) * x + soft_light_mix * sl
        x = torch.clamp(x, 0.0, 1.0)

    rgb_u8 = torch.clamp((x * 255.0).round(), 0, 255).to(torch.uint8).cpu().numpy()
    return BoundGrayscaleImage(
        (float(img.x_range[0]), float(img.x_range[1])),
        (float(img.y_range[0]), float(img.y_range[1])),
        vals_u8,
        rgb=rgb_u8,
    )


class ImageProcessNode(Node):
    """
    Обработка BoundGrayscaleImage: яркость, контраст, насыщенность, гамма, резкость, soft light.

    Вход / выход: image (BoundGrayscaleImage).
    RGB (если есть) обрабатывается как раньше, а alpha (values) теперь тоже проходит через
    яркость/контраст/гамму/резкость/soft light (т.к. alpha влияет на итоговый цвет в предпросмотре).
    """

    _SLIDER_KEYS = frozenset(_PARAM_RANGES.keys())

    def __init__(self, queue_size: int = 1000, name: Optional[str] = None) -> None:
        super().__init__(
            input_ports=["image"],
            output_ports=["image"],
            queue_size=queue_size,
            name=name,
        )
        self.set_param("brightness", 0.0)
        self.set_param("contrast", 1.0)
        self.set_param("saturation", 1.0)
        self.set_param("gamma", 1.0)
        self.set_param("sharpness", 0.0)
        self.set_param("soft_light", 0.0)

    def set_param(self, name: str, value: Any) -> None:
        if name in _PARAM_RANGES:
            lo, hi = _PARAM_RANGES[name]
            value = float(np.clip(float(value), lo, hi))
        super().set_param(name, value)

    def get_editor_hint(self) -> Optional[str]:
        return tr("node_img_proc_hint")

    def get_param_row_widget(self, name: str) -> Optional[str]:
        if name in self._SLIDER_KEYS:
            return "slider"
        return None

    def get_param_slider_range(self, name: str) -> Optional[Tuple[float, float]]:
        return _PARAM_RANGES.get(name)

    def get_param_display_name(self, name: str) -> Optional[str]:
        names = {
            "brightness": tr("node_img_proc_param_brightness"),
            "contrast": tr("node_img_proc_param_contrast"),
            "saturation": tr("node_img_proc_param_saturation"),
            "gamma": tr("node_img_proc_param_gamma"),
            "sharpness": tr("node_img_proc_param_sharpness"),
            "soft_light": "soft light",
        }
        return names.get(name)

    def process(self) -> None:
        while self.has_data("image"):
            raw = self.get_data("image")
            if not isinstance(raw, BoundGrayscaleImage):
                self.processed_count += 1
                continue
            defaults = {
                "brightness": 0.0,
                "contrast": 1.0,
                "saturation": 1.0,
                "gamma": 1.0,
                "sharpness": 0.0,
                "soft_light": 0.0,
            }
            with self.param_lock:
                p = {k: float(self.params.get(k, defaults[k])) for k in _PARAM_RANGES}
            out = _process_image(raw, p)
            self.send_data("image", out)
            self.processed_count += 1
