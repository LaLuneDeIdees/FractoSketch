# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

from __future__ import annotations

import base64
import gzip
from typing import Any, Optional

import numpy as np

from i18n import tr
from .bound_image import BoundGrayscaleImage
from .node import Node
from .tensor_compat import TORCH_AVAILABLE, is_point_batch

if TORCH_AVAILABLE:
    import torch
else:  # pragma: no cover
    torch = None  # type: ignore


class SampleOnTriggerNode(Node):
    """
    Запоминает последний вход input и выдаёт его при приходе trigger.

    Входы:
      - input: любые данные, запоминаются как последнее значение
      - trigger: любой объект; каждый элемент вызывает отправку сохранённого input
    Выход:
      - output: последнее сохранённое значение
    """

    def __init__(self, queue_size: int = 1000, name: Optional[str] = None) -> None:
        super().__init__(
            input_ports=["input", "trigger"],
            output_ports=["output"],
            queue_size=queue_size,
            name=name,
        )
        self._last_input = None

    def get_editor_hint(self) -> Optional[str]:
        return tr("node_sample_trigger_hint")

    def process(self) -> None:
        while self.has_data("input"):
            self._last_input = self.get_data("input")
            self.processed_count += 1

        triggered = False
        while self.has_data("trigger"):
            _ = self.get_data("trigger")
            self.processed_count += 1
            triggered = True
        if not triggered:
            return

        if self._last_input is not None:
            self.send_data("output", self._last_input)

    def get_save_payload(self) -> Optional[dict]:
        """
        Сохраняет последний input в безопасном бинарном формате:
        - point-batch (numpy/torch): float32 + gzip + base64
        - BoundGrayscaleImage: values/rgb uint8 + gzip + base64
        """
        with self.param_lock:
            last = self._last_input
        if last is None:
            return None

        image_payload = self._save_image_payload(last)
        if image_payload is not None:
            return image_payload

        points_payload = self._save_points_payload(last)
        if points_payload is not None:
            return points_payload

        return None

    def load_save_payload(self, payload: dict) -> None:
        if not isinstance(payload, dict):
            return

        loaded = self._load_image_payload(payload)
        if loaded is None:
            loaded = self._load_points_payload(payload)
        if loaded is None:
            return

        with self.param_lock:
            self._last_input = loaded

    def _save_points_payload(self, value: Any) -> Optional[dict]:
        if not is_point_batch(value):
            return None
        try:
            if isinstance(value, np.ndarray):
                arr = np.asarray(value, dtype=np.float32)
            elif TORCH_AVAILABLE and torch is not None and torch.is_tensor(value):
                arr = value.detach().to(dtype=torch.float32, device="cpu", non_blocking=False).contiguous().numpy()
            else:
                return None
            if arr.ndim != 2 or int(arr.shape[1]) < 2:
                return None
            packed = gzip.compress(arr.tobytes(), compresslevel=3)
            return {
                "kind": "point_batch",
                "points_f32_gz_b64": base64.b64encode(packed).decode("ascii"),
                "shape": [int(arr.shape[0]), int(arr.shape[1])],
                "dtype": "f32",
            }
        except Exception:
            return None

    def _load_points_payload(self, payload: dict) -> Optional[Any]:
        if str(payload.get("kind", "")) != "point_batch":
            return None
        b64 = payload.get("points_f32_gz_b64")
        shape = payload.get("shape")
        if b64 is None or not isinstance(shape, (list, tuple)) or len(shape) != 2:
            return None
        try:
            n = int(shape[0])
            k = int(shape[1])
            if n < 0 or k < 2:
                return None
            raw = gzip.decompress(base64.b64decode(str(b64)))
            arr = np.frombuffer(raw, dtype=np.float32).reshape((n, k))
            return np.ascontiguousarray(arr)
        except Exception:
            return None

    def _save_image_payload(self, value: Any) -> Optional[dict]:
        if not isinstance(value, BoundGrayscaleImage):
            return None
        try:
            vals = np.asarray(value.values, dtype=np.uint8)
            if vals.ndim != 2:
                return None
            yb, xb = int(vals.shape[0]), int(vals.shape[1])
            values_b64 = base64.b64encode(gzip.compress(vals.tobytes(), compresslevel=3)).decode("ascii")

            out = {
                "kind": "bound_image",
                "shape": [yb, xb],
                "x_range": [float(value.x_range[0]), float(value.x_range[1])],
                "y_range": [float(value.y_range[0]), float(value.y_range[1])],
                "values_u8_gz_b64": values_b64,
            }
            if value.rgb is not None:
                rgb = np.asarray(value.rgb, dtype=np.uint8)
                if rgb.ndim != 3 or int(rgb.shape[2]) != 3 or rgb.shape[0] != yb or rgb.shape[1] != xb:
                    return None
                out["rgb_u8_gz_b64"] = base64.b64encode(
                    gzip.compress(rgb.tobytes(), compresslevel=3)
                ).decode("ascii")
            return out
        except Exception:
            return None

    def _load_image_payload(self, payload: dict) -> Optional[Any]:
        if str(payload.get("kind", "")) != "bound_image":
            return None
        shape = payload.get("shape")
        xr = payload.get("x_range")
        yr = payload.get("y_range")
        vb64 = payload.get("values_u8_gz_b64")
        if (
            vb64 is None
            or not isinstance(shape, (list, tuple))
            or len(shape) != 2
            or not isinstance(xr, (list, tuple))
            or len(xr) != 2
            or not isinstance(yr, (list, tuple))
            or len(yr) != 2
        ):
            return None
        try:
            yb = int(shape[0])
            xb = int(shape[1])
            if yb <= 0 or xb <= 0:
                return None
            values = np.frombuffer(
                gzip.decompress(base64.b64decode(str(vb64))),
                dtype=np.uint8,
            ).reshape((yb, xb))
            rgb = None
            rb64 = payload.get("rgb_u8_gz_b64")
            if rb64 is not None:
                rgb = np.frombuffer(
                    gzip.decompress(base64.b64decode(str(rb64))),
                    dtype=np.uint8,
                ).reshape((yb, xb, 3))
            return BoundGrayscaleImage(
                (float(xr[0]), float(xr[1])),
                (float(yr[0]), float(yr[1])),
                values,
                rgb=rgb,
            )
        except Exception:
            return None
